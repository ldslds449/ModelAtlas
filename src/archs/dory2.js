/*
 * NVIDIA Nemotron-Labs Dory2.0（dory2）：Gated DeltaProduct + 少數 attention 的混合模型，中間一段循環。
 * 依 NVIDIA 給 vLLM 的實作（PR 69214 的 dory2.py、gated_delta_product.py）和 safetensors header：
 *   - 每層只放一個元件：Gated DeltaProduct、沒有位置編碼的 GQA，或 ReLU² FFN
 *   - 前段 → 循環核心（最多 n_recurrent_loops 輪，每個請求可以自己選）→ 後段；h_in 是前段的輸出
 *   - 循環核心和後段的每一層有 loop conditioning：由（目前進度、總輪數）算出向量 c，產生縮放、平移、輸出 gate，再加一個低秩 adapter
 *   - 每輪：r = state + h_in；第 2 輪起先過 seam 的入口 norm；跑完後用 state_update 和 exit gate 混回 state
 */
import { grp, op, par, res, root } from "../lib/graph/ir.js";
import { attnGrp, embedding, layerStack, lin, lmHead, mlp2, normGrp } from "../lib/graph/blocks.js";
import { makeKv } from "../lib/kvcache.js";
import { k } from "../lib/keypointTopics.js";

const KIND = { linear_attention: "delta_product", full_attention: "full_attention", mlp: "-" };
const TITLE = { delta_product: "DeltaProduct Layer", full_attention: "Attention Layer", "-": "Dense FFN Layer" };

function deltaProduct(s, x, P) {
  const [B, T, H] = x, g = s.gdp, q = g.nk * g.dk, kw = q * g.n, vw = g.nv * g.dv * g.n, out = g.nv * g.dv, ch = q + kw + vw, hs = [B, T, g.nv, g.dv];
  return grp("Gated DeltaProduct", { kind: "attn", shape: x, sub: `${g.nk} 個 Q、K head / ${g.nv} 個 V head · 每個 token 更新記憶 ${g.n} 次` }, [
    par([
      { label: "Q", c: [lin("q_proj", P + ".q_proj", H, q, x, false)] },
      { label: `K × ${g.n}`, c: [lin("k_proj", P + ".k_proj", H, kw, x, false)] },
      { label: `V × ${g.n}`, c: [lin("v_proj", P + ".v_proj", H, vw, x, false)] },
      { label: "β · DECAY", c: [
        lin("b_proj", P + ".b_proj", H, g.nv * g.n, x, false), op("β = sigmoid(b)", { kind: "ew", shape: [B, T, g.n, g.nv], sub: "每次更新各一個寫入強度" }),
        lin("a_proj", P + ".a_proj", H, g.nv, x, false),
        op("g = −exp(A) · softplus(a + dt_bias)", { kind: "ew", shape: [B, T, g.nv], sub: "α = exp(g)，記憶衰減", w: [[P + ".A_log", [g.nv]], [P + ".dt_bias", [g.nv]]] })] },
    ]),
    op("Depthwise causal Conv1d + SiLU", { kind: "mm", shape: [B, T, ch], sub: `Q、K、V 接在一起，kernel ${g.conv}`, w: [[P + ".conv1d.weight", [ch, 1, g.conv]]] }),
    op("正規化 Q、K，每個 head 給多個 V head 共用", { kind: "norm", shape: [B, T, g.nv, g.dk], sub: `L2 norm · 1 個 Q、K head 對 ${g.nv / g.nk} 個 V head` }),
    op(`${g.n} 次 delta rule 更新`, { kind: "mm", shape: hs, sub: `S ← α S，再依序做 ${g.n} 次 S ← (I − βⱼ kⱼ kⱼᵀ) S + βⱼ kⱼ vⱼᵀ · y = Sᵀ q` }),
    lin("z_proj", P + ".z_proj", H, out, x, false),
    op("⊙ SiLU(z)", { kind: "ew", shape: [B, T, out], sub: "輸出 gate" }),
    normGrp(s, "Gated RMSNorm", P + ".norm", [B, T, out]),
    lin("out_proj", P + ".out_proj", out, H, [B, T, out], false)]);
}

function conditioning(s, x, P) {
  const { cond: C, rank: R } = s, H = s.H, head = (name, d = H) => [[`${P}.${name}.weight`, [d, C]], [`${P}.${name}.bias`, [d]]];
  return grp("Loop Conditioning", { kind: "norm", shape: x, sub: "讓同一組權重知道現在是第幾輪" }, [
    op("(1 + γ(c)) x + β(c)", { kind: "ew", shape: x, sub: "依 c 縮放和平移", from: ["loop conditioner 的 c"], w: [...head("gamma_head"), ...head("beta_head")] }),
    R && res(lin("down_proj", P + ".down_proj", H, R, x, false),
      op("× adapter_gate(c)", { kind: "ew", shape: ["B", "T", R], w: head("adapter_gate", R) }),
      lin("up_proj", P + ".up_proj", R, H, ["B", "T", R], false)),
  ]);
}

export default {
  id: "dory2",
  name: "Dory2.0（循環 GDP）",
  modelTypes: ["dory2"],
  spec(c) {
    const layerTypes = c.layer_types.map(t => KIND[t]), a = c.n_input_layers;
    return { H: c.hidden_size, L: c.num_hidden_layers, V: c.vocab_size, I: c.intermediate_size, nh: c.num_attention_heads, nkv: c.num_key_value_heads, hd: c.head_dim, maxPos: c.max_position_embeddings,
      norm: "rms", eps: c.rms_norm_eps, tie: c.tie_word_embeddings, act: c.hidden_act, layerTypes,
      loop: { core_start: a, core_end: a + c.n_recurrent_layers, num_passes: c.n_recurrent_loops }, cond: c.loop_conditioning_hidden_size, rank: c.loop_adapter_rank, inputMix: c.loop_input_mixing,
      gdp: { nv: c.linear_num_value_heads, dv: c.linear_value_head_dim, nk: c.linear_num_key_heads, dk: c.linear_key_head_dim, conv: c.linear_conv_kernel_dim, n: c.linear_num_householder } };
  },
  build(s) {
    const x = ["B", "T", s.H], { core_start: a, core_end: b, num_passes: K } = s.loop, C = s.cond;
    const seam = (name, d = s.H) => [[`model.loop_seam.${name}.weight`, [d, C]], [`model.loop_seam.${name}.bias`, [d]]];
    const layer = (type, start, count, index) => {
      const P = `model.layers.${index}`, M = P + ".mixer", conditioned = start >= a;
      const mixer = type === "delta_product" ? deltaProduct(s, x, M)
        : type === "full_attention" ? attnGrp(s, x, { P: M, title: "NoPE Self-Attention", names: { q: "q_proj", k: "k_proj", v: "v_proj", o: "o_proj" }, causal: true, bias: {} })
        : mlp2(s, x, { P: M, up: "up_proj", down: "down_proj", I: s.I, bias: false });
      return grp(TITLE[type], { kind: "layer", shape: x, repeat: count > 1 ? count : undefined, rvar: "i", sub: count === 1 ? `第 ${start + 1} 層` : undefined }, [
        res(normGrp(s, "RMSNorm", P + ".norm", x), conditioned && conditioning(s, x, P + ".loop_conditioning"), mixer,
          conditioned && op("× (1 + gate(c))", { kind: "ew", shape: x, w: [[P + ".loop_conditioning.gate_head.weight", [s.H, C]], [P + ".loop_conditioning.gate_head.bias", [s.H]]] })),
      ]);
    };
    const part = (from, to) => layerStack(s.layerTypes.slice(from, to), layer, { x, offset: from });
    return root(
      op("input_ids", { kind: "io", shape: ["B", "T"] }),
      embedding(s, x, "model.embed_tokens.weight"),
      grp("前段", { kind: "layer", shape: x, badge: `${a} 層`, sub: `第 1～${a} 層，只跑一次；輸出叫 h_in` }, part(0, a)),
      grp("Loop Conditioner", { kind: "mlp", shape: [C], sub: "每輪一個向量 c，送到循環核心和後段的每一層" }, [
        op("sin / cos embedding", { kind: "emb", shape: [2 * C], sub: "目前進度（第幾輪 / 總輪數）和總輪數，各一半" }),
        lin("mlp.0", "model.loop_conditioner.mlp.0", 2 * C, C, [2 * C], true), op("SiLU", { kind: "ew", shape: [C] }),
        lin("mlp.2", "model.loop_conditioner.mlp.2", C, C, [C], true),
      ]),
      grp("循環核心", { kind: "layer", shape: x, badge: `重用最多 ${K} 輪`, sub: `第 ${a + 1}～${b} 層，各輪用同一組權重，每個請求可以選 1 到 ${K} 輪` }, [
        op("r = state + h_in", { kind: "ew", shape: x, sub: "第 1 輪的 state 就是 h_in" }),
        grp("Loop 入口（第 2 輪起）", { kind: "norm", shape: x }, [
          normGrp(s, "RMSNorm", "model.loop_seam.entry_norm", x),
          op("(1 + γ(c)) r + β(c)", { kind: "ew", shape: x, w: [...seam("entry_gamma"), ...seam("entry_beta")] }),
          s.inputMix && op("+ mix(c) ⊙ h_in", { kind: "ew", shape: x, sub: "再加一次前段的輸出", w: seam("input_mix") }),
        ]),
        ...part(a, b),
        op("state + σ(W r + b) ⊙ softplus(α) ⊙ (h − state)", { kind: "ew", shape: x, sub: "State update：每一維決定要接受多少新結果",
          w: [["model.state_update.proj.weight", [s.H, s.H]], ["model.state_update.proj.bias", [s.H]], ["model.state_update.base_alpha_raw", [s.H]]] }),
        op("Loop 出口 gate", { kind: "ew", shape: x, sub: "state ← state + gate(c) ⊙ (新的 state − state)；第 1 輪的 gate 從 1 開始", w: seam("exit_gate") }),
      ]),
      grp("後段", { kind: "layer", shape: x, badge: `${s.L - b} 層`, sub: `第 ${b + 1}～${s.L} 層，只跑一次` }, part(b, s.L)),
      normGrp(s, "Final RMSNorm", "model.norm_f", x),
      lmHead(s, x),
      op("logits", { kind: "io", shape: ["B", "T", s.V] }));
  },
  kv(s) {
    const { core_start: a, core_end: b, num_passes: K } = s.loop, g = s.gdp;
    const count = t => s.layerTypes.reduce((n, v, i) => n + (v === t ? i >= a && i < b ? K : 1 : 0), 0);
    const ch = g.nk * g.dk * (1 + g.n) + g.nv * g.dv * g.n;
    return makeKv([{ name: "Attention", layers: count("full_attention"), elems: 2 * s.nkv * s.hd, what: `K + V，循環核心的層每輪各一份（共 ${K} 輪）` }],
      [{ name: "Gated DeltaProduct", layers: count("delta_product"), bytes: g.nv * g.dk * g.dv * 4 + ch * (g.conv - 1) * 2, what: "FP32 遞迴矩陣 + BF16 卷積，每輪各一份" }],
      { mha: 4 * count("full_attention") * s.nh * s.hd });
  },
  keyPoints(s) {
    const { core_start: a, core_end: b, num_passes: K } = s.loop, n = t => s.layerTypes.filter(v => v === t).length;
    const att = n("full_attention"), inCore = s.layerTypes.slice(a, b).filter(t => t === "full_attention").length;
    return { infer: [
      k("arch", `${s.L} 層裡每層只放一個元件：${n("delta_product")} 層 Gated DeltaProduct、${att} 層 attention、${n("-")} 層 ReLU² FFN。`),
      k("cost", `中間 ${b - a} 層可以跑 1 到 ${K} 輪，每個請求自己選。多跑幾輪用同一組權重換更多計算，不用換模型。`),
      k("mem", `只有 ${att} 層 attention 要存 KV cache。跑 ${K} 輪、每輪各存一份時等於 ${att + inCore * (K - 1)} 層；官方也支援只留最後一輪，KV cache 就和跑 1 輪一樣大。`),
      k("ctx", "Attention 沒有位置編碼，順序由 DeltaProduct 和卷積提供。"),
      k("use", "同一個 checkpoint 可以用 1 輪當草稿、多輪做驗證，推測解碼不需要另一個草稿模型。"),
    ], train: [
      k("arch", "每輪都把前段的輸出 h_in 再加回來，跑很多輪也不會忘記原本的輸入。"),
      k("stable", "循環核心的每一層依「第幾輪、總共幾輪」調整縮放、平移和輸出 gate，同一組權重才能在不同輪做不同的事。"),
      k("arch", `Gated DeltaProduct 每個 token 對記憶做 ${s.gdp.n} 次 delta rule 更新，比 Gated DeltaNet 的 1 次能記住更複雜的狀態變化。`),
    ] };
  },
  dims: s => [["hidden", s.H], ["層數", s.L], ["循環", `${s.loop.core_end - s.loop.core_start} 層 × 最多 ${s.loop.num_passes} 輪`], ["heads", `${s.nh} Q / ${s.nkv} KV`], ["head_dim", s.hd], ["FFN", s.I], ["vocab", s.V]],
  sections: s => [
    ["循環", [["前段", `第 1～${s.loop.core_start} 層`], ["循環核心", `第 ${s.loop.core_start + 1}～${s.loop.core_end} 層，最多 ${s.loop.num_passes} 輪`], ["後段", `第 ${s.loop.core_end + 1}～${s.L} 層`], ["條件向量 c", `${s.cond} 維`], ["低秩 adapter", `rank ${s.rank}`]]],
    ["Gated DeltaProduct", [["Q、K heads", `${s.gdp.nk} × ${s.gdp.dk}`], ["V heads", `${s.gdp.nv} × ${s.gdp.dv}`], ["每個 token 更新", `${s.gdp.n} 次`], ["卷積寬度", s.gdp.conv]]],
    ["Attention", [["heads", `${s.nh} Q / ${s.nkv} KV`], ["head_dim", s.hd], ["位置編碼", "沒有"]]],
  ],
};
