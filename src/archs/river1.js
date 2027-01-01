/*
 * River-1（riverai-org/River-1-Base，river_1），依官方 repo 的 modeling_river1.py 和 safetensors header：
 *   - 每 global_every 層有 1 層全域 attention（最後一層也是）：KV 從 latent 展開（MLA）、沒有位置編碼；其他層是 sliding window GQA + partial RoPE
 *   - 4 條 residual stream，每個子層前後用 mHC 讀寫（simplex 讀取、Sinkhorn 混合），最後合併成一條
 *   - embedding、attention、MLP、輸出前的 RMSNorm 都再乘一個低秩的 sigmoid gate
 *   - K（或 MLA 的 latent）、attention 輸出、MLP 輸出各接一個 4 格的 causal depthwise 卷積，權重是每格一個向量 weight.{j}
 *   - Latent MoE：所有 expert 疊成一個 tensor；engram_config.layers（從 0 起算）的層前面加 Engram
 * 權重沒有 model. 前綴，矩陣存成 [in, out]（mHC 的 projection 例外，是 [out, in]）。
 */
import { grp, op, par, res, root } from "../lib/graph/ir.js";
import { embedding, headSplit, layerStack } from "../lib/graph/blocks.js";
import { makeKv } from "../lib/kvcache.js";
import { k } from "../lib/keypointTopics.js";
import { fmtP } from "../lib/format.js";

const B = "B", T = "T";
/** [in, out] 的線性層，權重名稱沒有 .weight */
const mat = (label, path, i, o, shape) => op(label, { kind: "mm", shape: [...shape.slice(0, -1), o], sub: `Linear ${i} → ${o}`, w: [[path, [i, o]]] });
const norm = (s, label, path, shape) => op(label, { kind: "norm", shape, sub: `RMSNorm · ε = ${s.eps}`, w: [[path + ".weight", [shape.at(-1)]]] });
const conv = (s, path, shape) => op("Short Convolution", { kind: "ew", shape, sub: `causal depthwise · kernel ${s.conv} · 不跨文件`,
  w: Array.from({ length: s.conv }, (_, j) => [`${path}.weight.${j}`, [shape.at(-1)]]) });

/** RMSNorm 之後乘上低秩 gate */
function gatedNorm(s, title, path, x, on) {
  const low = [B, T, s.gateRank];
  return grp(title, { kind: "norm", shape: x, sub: on ? `RMSNorm × 低秩 gate（rank ${s.gateRank}）` : `ε = ${s.eps}` }, [
    norm(s, "RMSNorm", path + ".norm", x),
    on && mat("gate w_down", path + ".gated_norm.w_down", s.H, s.gateRank, x),
    on && op("SiLU", { kind: "ew", shape: low }),
    on && mat("gate w_up", path + ".gated_norm.w_up", s.gateRank, s.H, low),
    on && op("× sigmoid(gate)", { kind: "ew", shape: x, sub: "每個 channel 一個 gate" })]);
}

function mhcRead(s, path, x) {
  const n = s.hc;
  return op("mHC 讀取與混合", { kind: "ew", shape: x, sub: `${s.simplex ? "softmax" : "sigmoid"} 讀取 ${n} 條 stream · Sinkhorn × ${s.sinkhorn}`,
    w: [[path + ".projection", [2 * n + n * n, n * s.H]], [path + ".scale", [3]], [path + ".pre_bias", [n]], [path + ".post_bias", [n]], [path + ".residual_bias", [n, n]]] });
}

function attention(s, x, P, global) {
  const { H, nh, hd } = s, nkv = global ? s.globalKv : s.nkv, q = [B, nh, T, hd], kw = nkv * hd, z = [B, T, s.latentKv], keys = global ? T : `min(T,${s.sliding})`;
  const qk = kv => op("RMSNorm（無權重）", { kind: "norm", shape: [B, kv, T, hd], sub: "每個 head 各自 normalize" });
  const rope = kv => !global && op(`RoPE（前 ${s.rotaryDim} 維）`, { kind: "rope", shape: [B, kv, T, hd], sub: `θ = ${s.ropeTheta} · partial RoPE · 相鄰兩維一組` });
  const repeat = op("repeat_kv", { kind: "sh", shape: q, sub: `每個 KV head 複製 ${nh / nkv} 份` });
  return grp(global ? "Multi-head Latent Attention" : "Self-Attention", { kind: "attn", shape: x,
    sub: global ? `KV latent ${s.latentKv} · ${nh} Q / ${nkv} KV heads · NoPE` : `${nh} Q / ${nkv} KV heads · head_dim ${hd} · sliding window ${s.sliding}` }, [
    par([
      { label: "Q", c: [mat("w_q", P + ".w_q", H, nh * hd, x), headSplit(nh, hd, x), qk(nh), rope(nh), op(`× ${s.qkMult}`, { kind: "ew", shape: q, sub: "固定倍率" }),
        global && op("SSMax：依位置放大 query", { kind: "ew", shape: q, sub: "文件越長倍率越大，attention 才不會被稀釋；沒有權重" })] },
      ...(global ? [{ label: "KV", c: [mat("w_c", P + ".w_c", H, s.latentKv, x), conv(s, P + ".sconv_c", z),
        par([{ label: "K", c: [mat("w_k", P + ".w_k", s.latentKv, kw, z), headSplit(nkv, hd, x), qk(nkv), repeat] },
          { label: "V", c: [mat("w_v", P + ".w_v", s.latentKv, kw, z), headSplit(nkv, hd, x), repeat] }])] }]
        : [{ label: "K", c: [mat("w_k", P + ".w_k", H, kw, x), conv(s, P + ".sconv_k", [B, T, kw]), headSplit(nkv, hd, x), qk(nkv), rope(nkv), repeat] },
          { label: "V", c: [mat("w_v", P + ".w_v", H, kw, x), headSplit(nkv, hd, x), repeat] }]),
    ]),
    op("Q · Kᵀ", { kind: "mm", shape: [B, nh, T, keys] }),
    op(`÷ √${hd} + ${global ? "causal" : "sliding window"} mask`, { kind: "ew", shape: [B, nh, T, keys], sub: "只看同一份文件" }),
    op("softmax", { kind: "sm", shape: [B, nh, T, keys] }),
    op("· V", { kind: "mm", shape: q }),
    op("扣掉和自己的 V 同方向的部分", { kind: "ew", shape: q, sub: "Exclusive Self-Attention：只留下從別的 token 讀到的新資訊" }),
    op("output gate", { kind: "ew", shape: q, sub: `2 · sigmoid(x · W)，每個 head 一個值`, w: [[P + ".attn_gate", [H, nh]]] }),
    op("transpose + reshape", { kind: "sh", shape: [B, T, nh * hd] }),
    mat("w_o", P + ".w_o", nh * hd, H, [B, T, nh * hd])]);
}

function swiglu(title, P, H, I, x, o = {}) {
  const mid = [...x.slice(0, -1), I], W = (name, i, j) => [[`${P}.${name}`, o.E ? [o.E, i, j] : [i, j]]];
  return grp(title, { kind: "mlp", shape: x, sub: `SwiGLU ${H} → ${I} → ${H}${o.sub ?? ""}`, badge: o.E && `× ${o.E}` }, [
    par([{ label: "GATE", c: [op("w_gate", { kind: "mm", shape: mid, w: W("w_gate", H, I) }), op("SiLU", { kind: "ew", shape: mid })] },
      { label: "UP", c: [op("w_up", { kind: "mm", shape: mid, w: W("w_up", H, I) })] }]),
    op("SiLU(gate) ⊙ up", { kind: "ew", shape: mid }),
    op("w_down", { kind: "mm", shape: x, w: W("w_down", I, H) })]);
}

function latentMoe(s, x, P) {
  const { E, k: top, I, sharedI, sharedN } = s.moe, D = s.latent, z = [B, T, D];
  return grp("Latent MoE", { kind: "mlp", shape: x, sub: `${E} experts · 每個 token 用 top-${top} · expert 在 ${D} 維裡計算` }, [
    par([
      { label: "ROUTED", c: [
        mat("router", P + ".mlp.router", s.H, E, x),
        op("加上偏差 → top-k", { kind: "sm", shape: [B, T, top], sub: `偏差只用於選擇 expert；權重是 sigmoid(原分數)，總和調成 ${s.moe.scale}`, w: [[P + ".mlp.router_bias", [E]]] }),
        mat("w_latent_down", P + ".mlp.w_latent_down", s.H, D, x),
        norm(s, "RMSNorm", P + ".mlp.latent_norm", z),
        swiglu("Experts", P + ".mlp.expert_mlp", D, I, z, { E, sub: ` · 每個 token 只跑 ${top} 個` }),
        op("× router 權重，加總", { kind: "ew", shape: z }),
        mat("w_latent_up", P + ".mlp.w_latent_up", D, s.H, z)] },
      ...Array.from({ length: sharedN }, (_, j) => ({ label: `SHARED ${j + 1}`, c: [swiglu("Shared Expert", `${P}.shared.${j}`, s.H, sharedI, x)] })),
    ]),
    op("相加", { kind: "ew", shape: x, sub: "routed + shared" })]);
}

function engram(s, P, rows, streams) {
  const e = s.engram, look = [B, T, e.lookups * e.dim];
  return grp("Engram", { kind: "emb", shape: streams, sub: `2～${e.max}-gram × ${e.heads} heads` }, [
    op("Token n-gram → 雜湊查表", { kind: "emb", shape: look, sub: `每個 token 讀 ${e.lookups} 列 × ${e.dim} 維`, w: [[P + ".table", [rows, e.dim]]] }),
    mat("wkv", P + ".wkv", look[2], (s.hc + 1) * s.H, look),
    op(`split → ${s.hc} 個 key、1 個共用 value`, { kind: "sh", shape: streams }),
    op("每條 stream 一個 gate × value", { kind: "ew", shape: streams, sub: "gate 看 stream 和 key 有多像", w: [[P + ".q", [s.hc, s.H]], [P + ".k", [s.hc, s.H]]] })]);
}

const isGlobal = t => t === "mla_attention";
export default {
  id: "river1",
  name: "River-1（mHC + SWA / MLA + Latent MoE + Engram）",
  modelTypes: ["river_1"],
  spec(c, cfg, { warnings }) {
    const L = c.num_hidden_layers, e = c.engram_config, sites = c.gated_norm_sites ?? [];
    if (c.dense_layers || !c.global_mla_projected) warnings.push("River-1 模板只畫 MoE 層和 MLA 全域層；這份 config 有 dense 層或一般的全域 attention，沒有畫對。");
    return { H: c.hidden_size, L, V: c.vocab_size, nh: c.num_attention_heads, nkv: c.local_kv_heads, hd: c.head_dim, maxPos: c.max_position_embeddings,
      norm: "rms", eps: c.layer_norm_eps, act: "silu", tie: c.tie_word_embeddings ?? false, sliding: c.sliding_window, qkNorm: true, qkMult: c.qk_mult,
      ropeTheta: c.rope_theta, rotaryDim: c.rotary_dim, conv: c.short_conv_kernel, kernel: c.short_conv_kernel, globalKv: c.global_mla_kv_heads, latentKv: c.global_mla_latent_dim,
      layerTypes: Array.from({ length: L }, (_, i) => (i + 1) % c.global_every === 0 || (c.final_layer_global && i + 1 === L) ? "mla_attention" : "sliding_attention"),
      hc: c.mhc_streams, sinkhorn: c.mhc_sinkhorn_iters, simplex: c.mhc_pre_simplex, gateRank: c.gated_norm_rank,
      gates: Object.fromEntries(["embedding", "attention", "mlp", "readout"].map(n => [n, sites.includes(n)])),
      latent: c.latent_dim,
      moe: { E: c.num_experts, k: c.num_experts_per_token, I: c.expert_intermediate_size, sharedI: c.shared_expert_intermediate_size, sharedN: c.num_shared_experts,
        sharedGate: false, router: "sigmoid", normTopk: true, nGroup: null, topkGroup: null, scale: c.router_combine_sum, auxCoef: null, correctionBias: true },
      engramLayers: e?.layers ?? [], engramCols: e && (e.max_ngram - 1) * e.heads, engramRows: e?.table_rows ?? {}, engram: e && { dim: e.dim, heads: e.heads, max: e.max_ngram, lookups: (e.max_ngram - 1) * e.heads } };
  },
  build(s) {
    const x = [B, T, s.H], streams = [B, T, s.hc, s.H];
    const write = () => op("mHC 寫回 residual streams", { kind: "ew", shape: streams, sub: "R ← 混合矩陣ᵀ · R + 每條 stream 的倍率 · y" });
    const layer = (type, start, count, index) => {
      const P = `layers.${index}`, global = isGlobal(type), rows = count === 1 && s.engramLayers.includes(start) ? s.engramRows[start] : 0;
      return grp(global ? "MLA Decoder Layer" : "Local Attention Layer", { kind: "layer", shape: streams, repeat: count > 1 ? count : undefined, rvar: "i",
        sub: count === 1 ? `第 ${start + 1} 層${rows ? " · 含 Engram" : ""}` : undefined }, [
        rows && res(engram(s, P + ".engram", rows, streams)),
        mhcRead(s, P + ".attn.mhc", x), gatedNorm(s, "Gated RMSNorm", P + ".attn", x, s.gates.attention),
        attention(s, x, P + ".attn", global), conv(s, P + ".sconv_attn", x), write(),
        mhcRead(s, P + ".mlp.mhc", x), gatedNorm(s, "Gated RMSNorm", P + ".mlp", x, s.gates.mlp),
        latentMoe(s, x, P), conv(s, P + ".sconv_mlp", x), write()]);
    };
    return root(op("input_ids", { kind: "io", shape: [B, T] }), embedding(s, x, "token_embed"),
      gatedNorm(s, "Gated RMSNorm", "embed", x, s.gates.embedding),
      op(`複製成 ${s.hc} 條 residual stream`, { kind: "sh", shape: streams }),
      layerStack(s.layerTypes, layer, { x: streams, prefix: "layers", special: new Set(s.engramLayers) }),
      op("mHC 合併 residual streams", { kind: "ew", shape: x, sub: "每條 stream 一個權重，softmax 後加總",
        w: [["final.mhc.projection", [s.hc, s.hc * s.H]], ["final.mhc.scale", [1]], ["final.mhc.bias", [s.hc]]] }),
      gatedNorm(s, "Final Gated RMSNorm", "final", x, s.gates.readout),
      op("LM Head", { kind: "emb", shape: [B, T, s.V], sub: `Linear ${s.H} → ${s.V}`, w: [["output_proj", [s.H, s.V]]] }),
      op("logits", { kind: "io", shape: [B, T, s.V] }));
  },
  /** 全域層依官方實作存展開後的 K、V（River1Cache）；latent 只在計算時用到 */
  kv(s) {
    const g = s.layerTypes.filter(isGlobal).length, n = s.L - g, tail = (s.conv - 1) * 2;
    return makeKv([
      { name: "全域 MLA 層", layers: g, elems: 2 * s.globalKv * s.hd, what: `2（K 和 V）× ${s.globalKv} 個 KV head × head_dim ${s.hd}` },
      { name: "Sliding window 層", layers: n, elems: 2 * s.nkv * s.hd, what: `2（K 和 V）× ${s.nkv} 個 KV head × head_dim ${s.hd}`, window: s.sliding },
    ], [
      { name: "卷積狀態（attention、MLP 輸出）", layers: s.L, bytes: 2 * s.H * tail, what: `2 × ${s.H} 個 channel × 前 ${s.conv - 1} 個 token × 2 bytes` },
      { name: "卷積狀態（K）", layers: n, bytes: s.nkv * s.hd * tail, what: `${s.nkv * s.hd} 個 channel × 前 ${s.conv - 1} 個 token × 2 bytes` },
      { name: "卷積狀態（MLA latent）", layers: g, bytes: s.latentKv * tail, what: `${s.latentKv} 個 channel × 前 ${s.conv - 1} 個 token × 2 bytes` },
    ], { full: 2 * s.L * s.nh * s.hd * 2, notes: [`照官方 Transformers 實作，全域層存展開後的 K、V。也可以只存 ${s.latentKv} 維的 latent，用到時再展開，每個 token 會小很多。`] });
  },
  keyPoints(s) {
    const g = s.layerTypes.filter(isGlobal).length, table = s.engramLayers.reduce((a, i) => a + s.engramRows[i] * s.engram.dim, 0);
    return { infer: [
      k("arch", `${s.L} 層裡有 ${s.L - g} 層只看最近 ${s.sliding} 個 token，只有 ${g} 層看全部前文。`),
      k("ctx", `全域層沒有位置編碼，改成依位置放大 query（SSMax）；sliding window 層只旋轉前 ${s.rotaryDim} 維。`),
      k("cost", `Expert 在 ${s.latent} 維裡計算（hidden 是 ${s.H} 維），每個 token 從 ${s.moe.E} 個選 ${s.moe.k} 個，另外固定跑 ${s.moe.sharedN} 個 shared expert。`),
      table && k("mem", `第 ${s.engramLayers.map(i => i + 1).join("、")} 層前面有 Engram，兩張表共 ${fmtP(table)} 參數。每個 token 每張表只讀 ${s.engram.lookups} 列，所以官方建議放在 CPU 記憶體。`),
    ].filter(Boolean), train: [
      k("stable", `mHC 用 ${s.hc} 條 residual stream；混合矩陣每次做 ${s.sinkhorn} 輪 Sinkhorn，避免數值一路變大。`),
      k("stable", `Q、K 各做一次沒有權重的 RMSNorm，Q 再乘固定倍率 ${s.qkMult}。`),
      k("stable", "router 的偏差只用來選 expert，讓每個 expert 分到的 token 數接近；加權時用沒加偏差的分數。"),
      k("arch", "attention 的輸出會扣掉和自己 value 同方向的部分，這一層只負責帶回別的 token 的資訊。"),
    ] };
  },
  dims: s => [["hidden", s.H], ["層數", s.L], ["heads", `${s.nh} Q / ${s.nkv} KV`], ["head_dim", s.hd], ["experts", `${s.moe.E} 選 ${s.moe.k}`], ["latent", s.latent], ["vocab", s.V]],
  sections: (s, { yes, ffn }) => [
    ["架構", [["模型類別", s.arch], ["層數", `${s.L}（${s.layerTypes.filter(isGlobal).length} 層全域）`], ["hidden", s.H], ["residual", `${s.hc} 條 stream（mHC，Sinkhorn × ${s.sinkhorn}）`], ["vocab", s.V], ["最長位置", s.maxPos], ["共用 embedding", yes(s.tie)]]],
    ["序列混合", [["Sliding window 層", `${s.nh} Q / ${s.nkv} KV · head_dim ${s.hd} · 視窗 ${s.sliding} · RoPE 前 ${s.rotaryDim} 維（θ = ${s.ropeTheta}）`],
      ["全域層", `MLA · latent ${s.latentKv} · ${s.nh} Q / ${s.globalKv} KV · NoPE + SSMax`], ["Short Convolution", `kernel ${s.conv}：K 或 latent、attention 輸出、MLP 輸出`]]],
    ["FFN", [...ffn, ["Latent 寬度", s.latent]]],
    ["其他", [["Norm", `RMSNorm × 低秩 gate（rank ${s.gateRank}）`], s.engram && ["Engram", `第 ${s.engramLayers.map(i => i + 1).join("、")} 層 · 2～${s.engram.max}-gram · ${s.engram.heads} heads × ${s.engram.dim} 維`]].filter(Boolean)]],
};
