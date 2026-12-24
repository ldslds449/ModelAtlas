/* Ai2 Olmicro：4 層線性注意力 + 1 層 gated attention，sandwich norm。線性注意力是 Gated DeltaNet，但 Q / K / V 各有自己的投影和卷積 */
import { makeKv } from "../lib/kvcache.js";
import { grp, op, par, res, root } from "../lib/graph/ir.js";
import { attnGrp, embedding, gatedMlp, layerStack, lin, lmHead, normGrp } from "../lib/graph/blocks.js";
import { k } from "../lib/keypointTopics.js";

function gdn(s, x, P) {
  const [B, T, H] = x, l = s.lin, q = l.nk * l.dk, v = l.nv * l.dv;
  const branch = (name, w) => ({ label: name.toUpperCase(), c: [lin(`${name}_proj`, `${P}.${name}_proj`, H, w, x, false),
    op(`causal conv1d (k=${l.conv}) + SiLU`, { kind: "ew", shape: [B, T, w], sub: "depthwise", w: [[`${P}.${name}_conv1d.weight`, [w, 1, l.conv]]] })] });
  return grp("Gated DeltaNet", { kind: "attn", shape: x, sub: `linear attention · ${l.nk} K / ${l.nv} V heads · ${l.dk}/${l.dv} dim` }, [
    par([branch("q", q), branch("k", q), branch("v", v),
      { label: "β · DECAY", c: [lin("b_proj", P + ".b_proj", H, l.nv, x, false),
        op(l.neg ? "β = 2 · sigmoid(b)" : "β = sigmoid(b)", { kind: "ew", shape: [B, T, l.nv], sub: l.neg ? "寫入強度，最大到 2：可以把舊內容反過來寫" : "寫入強度" }),
        lin("a_proj", P + ".a_proj", H, l.nv, x, false),
        op("g = −exp(A) · softplus(a + dt_bias)", { kind: "ew", shape: [B, T, l.nv], sub: "α = exp(g)，記憶衰減", w: [[P + ".A_log", [l.nv]], [P + ".dt_bias", [l.nv]]] })] }]),
    op("gated delta rule", { kind: "mm", shape: [B, T, l.nv, l.dv], sub: "S = α(I − β k kᵀ) S + β k vᵀ · y = Sᵀ q" }),
    op("RMSNorm(y)", { kind: "norm", shape: [B, T, v], sub: "每個 head 各自 normalize", w: [[P + ".o_norm.weight", [l.dv]]] }),
    lin("g_proj", P + ".g_proj", H, v, x, false), op("⊙ SiLU(gate)", { kind: "ew", shape: [B, T, v] }),
    lin("o_proj", P + ".o_proj", v, H, [B, T, v], false)]);
}

export default {
  id: "olmicro", name: "Olmicro", modelTypes: ["olmicro"],
  spec: (c, cfg) => ({ H: c.hidden_size, L: c.num_hidden_layers, V: c.vocab_size, I: c.intermediate_size, nh: c.num_attention_heads, nkv: c.num_key_value_heads, hd: c.head_dim,
    maxPos: c.max_position_embeddings, act: c.hidden_act, norm: "rms", eps: c.rms_norm_eps, tie: c.tie_word_embeddings ?? false, qkNorm: c.use_head_qk_norm, sandwich: true, scale: c.embed_scale,
    rope: c.rope_parameters?.rope_theta != null, ropeTheta: c.rope_parameters?.rope_theta, gate: c.use_attention_gate,
    lin: { nk: c.linear_num_key_heads, nv: c.linear_num_value_heads, dk: c.linear_key_head_dim, dv: c.linear_value_head_dim, conv: c.linear_conv_kernel_dim, neg: c.linear_allow_neg_eigval }, layerTypes: c.layer_types }),
  build(s) {
    const x = ["B", "T", s.H];
    return root(op("input_ids", { kind: "io", shape: ["B", "T"] }), embedding(s, x, "model.embed_tokens.weight"),
      op(`× √${s.H}`, { kind: "ew", shape: x, sub: "embedding 縮放" }), normGrp(s, "Embedding RMSNorm", "model.embed_norm", x),
      layerStack(s.layerTypes, (type, start, count, i) => {
        const P = `model.layers.${i}`, linear = type === "linear_attention";
        return grp(linear ? "GDN Layer" : "Attention Layer", { kind: "layer", shape: x, repeat: count, rvar: "i" }, [
          res(normGrp(s, "RMSNorm", P + ".input_layernorm", x), linear ? gdn(s, x, P + ".linear_attn") : attnGrp(s, x, { P: P + ".self_attn",
            names: { q: "q_proj", k: "k_proj", v: "v_proj", o: "o_proj" }, rope: s.rope, causal: true, bias: {}, attnGate: s.gate ? s.nh * s.hd : 0, attnGateName: "attn_gate",
            title: s.rope ? undefined : "NoPE Self-Attention" }), normGrp(s, "RMSNorm (post-attn)", P + ".post_attention_layernorm", x)),
          res(normGrp(s, "RMSNorm", P + ".ffn_layernorm", x), gatedMlp(s, x, P + ".mlp", s.I), normGrp(s, "RMSNorm (post-ffn)", P + ".post_feedforward_layernorm", x))]);
      }, { x }), normGrp(s, "Final RMSNorm", "model.norm", x), lmHead(s, x), op("logits", { kind: "io", shape: ["B", "T", s.V] }));
  },
  kv(s) {
    const La = s.layerTypes.filter(t => t !== "linear_attention").length, l = s.lin;
    return makeKv([{ name: "Gated Attention", layers: La, elems: 2 * s.nkv * s.hd, what: "K + V" }], [
      { name: "Gated DeltaNet", layers: s.L - La, bytes: l.nv * l.dk * l.dv * 4 + (2 * l.nk * l.dk + l.nv * l.dv) * l.conv * 2, what: "FP32 遞迴矩陣 + BF16 卷積" }], { full: 4 * s.L * s.nkv * s.hd });
  },
  keyPoints: s => ({ infer: [k("arch", `每 5 層有 4 層是 Gated DeltaNet（固定大小的狀態），只有 ${s.layerTypes.filter(t => t !== "linear_attention").length} 層 attention 需要 KV cache。`),
    ...(s.rope ? [] : [k("ctx", "config 沒有設定 RoPE，attention 層不加位置編碼，順序由 Gated DeltaNet 層提供。")])],
  train: [k("stable", "Sandwich norm：attention 和 FFN 前後都有 RMSNorm；embedding 放大 √hidden 之後也先做一次 RMSNorm。"), ...(s.lin.neg ? [k("arch", "β 可以到 2，更新矩陣能有負的特徵值，線性層因此能表示「正負翻轉」這類狀態。")] : [])] }),
};
