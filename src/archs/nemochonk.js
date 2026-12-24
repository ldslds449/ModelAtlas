/*
 * Mistral 5 NemoChonk（Nano 95B-A7B、Flash 422B-A24B）。Hub 上只有 params.json，沒有 modeling 程式；
 * 結構依 safetensors header 和 params.json，模型檔的 config 就是 params.json（多補 model_type）。
 *   - hybrid_layer_pattern 一個字母一層：M = Gated DeltaProduct、* = 稀疏注意力、E = Latent MoE、- = dense FFN（和 Nemotron-H 的寫法一樣）
 *   - wide residual：3 條 residual stream。每層用 read_logit 混合後讀出，寫回時每條 stream 各有自己的寫入量和保留率，最後 readout 合併
 *   - 完全沒有位置編碼（nope）；FFN 是不分 gate 的 ReLU²
 *   - 權重是 Mistral 的命名（layers.{i}.attention.wq、experts.{e}.w1 …）；E 層的權重存在前一層的編號底下（第 i 層的 MoE 在 layers.{i−1}）
 */
import { makeKv } from "../lib/kvcache.js";
import { grp, op, par, renamePaths, res, root } from "../lib/graph/ir.js";
import { embedding, headSplit, layerStack, lin, lmHead, normGrp, sparseIndexer } from "../lib/graph/blocks.js";
import { k } from "../lib/keypointTopics.js";

const bare1d = (label, path, n, kernel, shape) => op(label, { kind: "mm", shape, sub: `每個 channel 各自卷積，kernel ${kernel}`, w: [[path + ".weight", [n, kernel]]] });

function relu2(s, x, P, I, title, o = {}) {
  const H = x.at(-1), mid = [...x.slice(0, -1), I];
  return grp(title, { kind: "mlp", shape: x, sub: `${H} → ${I} → ${H} · ReLU²`, repeat: o.repeat, rvar: o.rvar }, [
    lin("w1", P + ".w1", H, I, x, false),
    op("ReLU²", { kind: "ew", shape: mid, sub: `max(0, x)²，不分 gate${s.clamp ? `；先用 ${s.clamp} · tanh(x / ${s.clamp}) 限制大小` : ""}` }),
    lin("w2", P + ".w2", I, H, mid, false)]);
}

function deltaProduct(s, x, P) {
  const [B, T, H] = x, g = s.gdp, q = g.nqk * g.dk, kw = q * g.n, vw = g.nv * g.dv * g.n, out = g.nv * g.dv, hs = [B, T, g.nv, g.dv];
  return grp("Gated DeltaProduct", { kind: "attn", shape: x, sub: `${g.nqk} heads · key ${g.dk} / value ${g.dv} 維 · 每個 token 更新記憶 ${g.n} 次` }, [
    par([
      { label: "Q", c: [lin("wq", P + ".wq", H, q, x, false), bare1d("causal conv1d + SiLU", P + ".q_conv1d", q, g.conv, [B, T, q])] },
      { label: `K × ${g.n}`, c: [lin("wk", P + ".wk", H, kw, x, false), bare1d("causal conv1d + SiLU", P + ".k_conv1d", kw, g.conv, [B, T, kw]),
        op(`split → ${g.n} 組 key`, { kind: "sh", shape: [B, T, g.n, g.nqk, g.dk] })] },
      { label: `V × ${g.n}`, c: [lin("wv", P + ".wv", H, vw, x, false), bare1d("causal conv1d + SiLU", P + ".v_conv1d", vw, g.conv, [B, T, vw]),
        op(`split → ${g.n} 組 value`, { kind: "sh", shape: [B, T, g.n, g.nv, g.dv] })] },
      { label: "β · DECAY", c: [lin("w_beta", P + ".w_beta", H, g.nqk * g.n, x, false), op("β（每次更新各一個寫入強度）", { kind: "ew", shape: [B, T, g.n, g.nqk] }),
        lin("w_decay", P + ".w_decay", H, g.nqk, x, false),
        op("g = −exp(A) · softplus(d + dt_bias)", { kind: "ew", shape: [B, T, g.nqk], sub: `α = exp(g)，記憶衰減${g.lower != null ? `；g 不低於 ${g.lower}` : ""}`, w: [[P + ".decay.A_log", [g.nqk]], [P + ".decay.dt_bias", [g.nqk]]] })] },
    ]),
    op(`${g.n} 次 delta rule 更新`, { kind: "mm", shape: hs, sub: `S ← α S，再依序做 ${g.n} 次 S ← (I − βⱼ kⱼ kⱼᵀ) S + βⱼ kⱼ vⱼᵀ · y = Sᵀ q` }),
    op("RMSNorm(y)", { kind: "norm", shape: [B, T, out], w: [[P + ".o_norm.weight", [out]]] }),
    lin("wo_gate", P + ".wo_gate", H, out, x, false),
    op("⊙ SiLU(gate)", { kind: "ew", shape: [B, T, out], sub: "Mamba-2 式的輸出 gate" }),
    lin("wo", P + ".wo", out, H, [B, T, out], false)]);
}

function sparseAttention(s, x, P) {
  const [B, T, H] = x, { nh, nkv, hd } = s, top = `min(T,${s.dsa.topk})`, h = [B, nh, T, hd];
  return grp("Sparse NoPE Attention", { kind: "attn", shape: x, sub: `MQA · ${nh} Q / ${nkv} KV heads · head_dim ${hd} · 每個 query 最多看 ${s.dsa.topk} 個 token` }, [
    par([
      { label: "Q", c: [lin("wq", P + ".wq", H, nh * hd, x, false), headSplit(nh, hd, x)] },
      { label: "K", c: [lin("wk", P + ".wk", H, nkv * hd, x, false), headSplit(nkv, hd, x)] },
      { label: "V", c: [lin("wv", P + ".wv", H, nkv * hd, x, false), headSplit(nkv, hd, x)] },
    ]),
    sparseIndexer(s, x, P + ".indexer", s.dsa),
    op("Q · Kᵀ（只算選中的 token）", { kind: "mm", shape: [B, nh, T, top] }), op(`÷ √${hd} → softmax`, { kind: "sm", shape: [B, nh, T, top] }),
    op("· V", { kind: "mm", shape: h }), op("transpose + reshape", { kind: "sh", shape: [B, T, nh * hd] }),
    lin("wo", P + ".wo", nh * hd, H, [B, T, nh * hd], false)]);
}

function latentMoe(s, x, P) {
  const { E, k: top, I, sharedI } = s.moe, D = s.latent, z = ["B", "T", D], streams = ["B", "T", `${s.streams}×${s.H}`];
  return grp("Latent MoE", { kind: "mlp", shape: x, sub: `${E} experts · 每個 token 用 top-${top} · expert 在 ${D} 維裡計算` }, [
    par([
      { label: "ROUTED", c: [
        s.shortcut && op("Shortcut 讀取", { kind: "ew", shape: x, sub: `從 ${s.streams} 條 stream 另外讀一次`, from: [`${s.streams} 條 residual stream`], w: [[P + ".shortcut_moe_reader.read_logit", [s.streams]]] }),
        s.shortcut && normGrp(s, "RMSNorm", P + ".shortcut_moe_pre_norm", x),
        lin("router", P + ".gate", s.H, E, x, false),
        op("sigmoid → top-k", { kind: "sm", shape: ["B", "T", top], sub: "選中的分數正規化成總和 1；偏差只用於負載平衡", w: [[P + ".router_biases", [E]]] }),
        lin("routed_expert_down_proj", P + ".routed_expert_down_proj", s.H, D, x, false),
        relu2(s, z, P + ".experts.{e}", I, "Expert", { repeat: E, rvar: "e" }),
        op("加權相加", { kind: "ew", shape: z, sub: `× router 權重 × ${s.moe.scale}` }),
        normGrp(s, "RMSNorm", P + ".routed_expert_norm", z),
        lin("routed_expert_up_proj", P + ".routed_expert_up_proj", D, s.H, z, false)] },
      { label: "SHARED", c: [relu2(s, x, P + ".shared_experts", sharedI, "Shared Expert")] },
    ]),
    op("相加", { kind: "ew", shape: x, sub: "routed + shared" })]);
}

/* E 層先寫成 layers.{層號}.@moe.…，展開成區塊之後再把層號減 1 */
const moeIndex = path => path.replace(/^layers\.(\d+|\{L(\d+)(\+i)?\})\.@moe\./, (m, n, start, plus) =>
  `layers.${start == null ? n - 1 : `{L${start - 1}${plus ?? ""}}`}.`);

const KIND = { M: "delta_product", "*": "sparse_attention", E: "E", "-": "-" };
export default {
  id: "nemochonk",
  name: "Mistral 5 NemoChonk",
  modelTypes: ["nemochonk"],
  spec(c, cfg, { warnings }) {
    const pattern = [...c.hybrid_layer_pattern], m = c.moe, g = c.gdp;
    if (m.shortcut_moe_pos1) warnings.push("官方沒有公開 shortcut MoE 的實作：依權重名稱推測，routed expert 的輸入另外從 residual stream 讀一次（有自己的讀取權重和 norm）。");
    return { H: c.dim, L: c.n_layers, V: c.vocab_size, I: c.hidden_dim, nh: c.n_heads, nkv: c.n_kv_heads, hd: c.head_dim, maxPos: c.max_position_embeddings,
      norm: "rms", eps: c.norm_eps, tie: c.tied_embeddings, act: "relu2", clamp: c.squared_relu_tanh_clamp_scale, nope: c.nope === "nope",
      pattern, layerTypes: pattern.map(t => KIND[t]), ffnTypes: pattern.map(t => t === "E" ? "moe" : t === "-" ? "dense" : null),
      streams: c.residual.wide_residual.num_residuals, latent: m.expert_latent_dim, shortcut: m.shortcut_moe_pos1,
      gdp: { nqk: g.n_qk_heads, nv: g.n_v_heads, dk: g.qk_head_dim, dv: g.v_head_dim, conv: g.conv_kernel_size, n: g.num_householder, lower: g.decay?.lower_bound },
      dsa: { heads: c.dsa.n_heads, width: c.dsa.head_dim, topk: c.dsa.topk, inputNorm: true, noScale: !c.dsa.ssmax_scaling },
      moe: { E: m.num_experts, k: m.num_experts_per_tok, I: m.expert_hidden_dim, sharedI: m.num_shared_experts * m.expert_hidden_dim, sharedN: m.num_shared_experts,
        sharedGate: false, router: "sigmoid", normTopk: m.renorm_strategy === "NORMALIZED_SIGMOID", nGroup: null, topkGroup: null, scale: m.routed_scale, auxCoef: null, correctionBias: m.use_load_balancing_bias },
      mtp: c.mtp?.n_layers ?? 0, mtpDepth: c.mtp?.depth };
  },
  build(s) {
    const x = ["B", "T", s.H], n = s.streams, streams = ["B", "T", `${n}×${s.H}`];
    const layer = (type, start, count, index) => {
      const P = `layers.${index}${type === "E" ? ".@moe" : ""}`, mix = type === "M" || type === "*", c = P + (mix ? ".attention_connection" : ".ffn_connection");
      const block = { M: () => deltaProduct(s, x, P + ".attention"), "*": () => sparseAttention(s, x, P + ".attention"),
        E: () => latentMoe(s, x, P), "-": () => relu2(s, x, P + ".ffn.ffn", s.I, "MLP") }[type]();
      return grp({ M: "DeltaProduct Layer", "*": "Sparse Attention Layer", E: "MoE Layer", "-": "Dense FFN Layer" }[type], { kind: "layer", shape: streams, repeat: count, rvar: "i", sub: `第 ${start + 1} 層${count > 1 ? "起" : ""}` }, [
        op("Wide Residual 讀取", { kind: "ew", shape: x, sub: `${n} 條 stream 依學得的權重混合成一條`, w: [[c + ".reader.read_logit", [n]]] }),
        normGrp(s, "RMSNorm", P + (mix ? ".attention_norm" : ".ffn_norm"), x), block,
        op("Wide Residual 寫回", { kind: "ew", shape: streams, sub: "Rᵢ ← 保留率ᵢ · Rᵢ + 寫入量ᵢ · y", w: [[c + ".writer.write_logit", [n]], [c + ".writer.discount.retention_logit", [n]]] })]);
    };
    const graph = root(op("input_ids", { kind: "io", shape: ["B", "T"] }), embedding(s, x, "tok_embeddings.weight"),
      op(`展開成 ${n} 條 residual stream`, { kind: "sh", shape: streams }),
      layerStack(s.pattern, layer, { x: streams, prefix: "layers" }),
      op("Wide Residual 合併", { kind: "ew", shape: x, w: [["wide_residual_readout.read_logit", [n]]] }),
      normGrp(s, "Final RMSNorm", "norm", x), lmHead(s, x, { path: "output.weight" }), op("logits", { kind: "io", shape: ["B", "T", s.V] }),
      s.mtp && op(`MTP 模組 × ${s.mtp}`, { kind: "io", sub: `speculative decoding 用，同一層重複 ${s.mtpDepth} 次；權重另存在 mtp_*，未畫出` }));
    renamePaths(graph, moeIndex);
    return graph;
  },
  kv(s) {
    const count = t => s.pattern.filter(v => v === t).length, g = s.gdp, ch = g.nqk * g.dk * (1 + g.n) + g.nv * g.dv * g.n;
    return makeKv([
      { name: "稀疏注意力", layers: count("*"), elems: 2 * s.nkv * s.hd, what: `K + V，${s.nkv} 個 KV head` },
      { name: "稀疏注意力的索引 key", layers: count("*"), elems: s.dsa.width, what: `每個 token ${s.dsa.width} 維` },
    ], [{ name: "Gated DeltaProduct", layers: count("M"), bytes: g.nv * g.dk * g.dv * 4 + ch * g.conv * 2, what: "FP32 遞迴矩陣 + BF16 卷積" }]);
  },
  keyPoints(s, { kv }) {
    const n = t => s.pattern.filter(v => v === t).length;
    return { infer: [
      k("arch", `${s.L} 層裡每層只放一個元件：${n("M")} 層 Gated DeltaProduct、${n("*")} 層稀疏注意力、${n("E")} 層 Latent MoE、${n("-")} 層 dense FFN。`),
      k("mem", `只有 ${n("*")} 層稀疏注意力要存 KV cache，而且只有 ${s.nkv} 個 KV head。`),
      k("ctx", `稀疏注意力先用 ${s.dsa.heads} 個小 head 打分，每個 query 最多看 ${s.dsa.topk} 個 token；整個模型沒有位置編碼，順序由 DeltaProduct 和卷積提供。`),
      k("cost", `Expert 在 ${s.latent} 維裡計算（hidden 是 ${s.H} 維），每個 token 從 ${s.moe.E} 個選 ${s.moe.k} 個。`),
    ], train: [
      k("arch", `Gated DeltaProduct 每個 token 對記憶做 ${s.gdp.n} 次 delta rule 更新，比 Gated DeltaNet 的 1 次能記住更複雜的狀態變化。`),
      k("stable", `Wide residual 有 ${s.streams} 條 stream，每條有自己的保留率，有的保留早期資訊，有的更新得快。`),
      s.clamp && k("stable", `ReLU² 的輸入先用 tanh 限制在 ±${s.clamp}，避免平方之後數值太大。`),
    ].filter(Boolean) };
  },
  dims: s => [["hidden", s.H], ["層數", s.L], ["heads", `${s.nh} Q / ${s.nkv} KV`], ["head_dim", s.hd], ["experts", `${s.moe.E} 選 ${s.moe.k}`], ["latent", s.latent], ["vocab", s.V]],
  sections: (s, { ffn }) => [
    ["架構", [["模型類別", s.arch], ["層數", `${s.L}（一層一個元件）`], ["hidden", s.H], ["residual", `${s.streams} 條 stream（wide residual）`], ["最長位置", s.maxPos], ["位置編碼", "沒有（NoPE）"]]],
    ["序列混合", [["Gated DeltaProduct", `${s.gdp.nqk} heads · key ${s.gdp.dk} / value ${s.gdp.dv} 維 · 每個 token 更新 ${s.gdp.n} 次 · conv ${s.gdp.conv}`],
      ["稀疏注意力", `${s.nh} Q / ${s.nkv} KV · head_dim ${s.hd} · top-${s.dsa.topk}`], ["索引器", `${s.dsa.heads} heads × ${s.dsa.width}`]]],
    ["FFN", [...ffn, ["Latent 寬度", s.latent], ["激活", "ReLU²（不分 gate）"]]]],
};
