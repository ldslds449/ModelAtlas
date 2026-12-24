/*
 * Step 3.5（step3p5）和 Step-5（step5，多模態版外層是 step5_vl）。
 *   - 每 4 層 1 層 full attention，其他是 sliding window；head-wise 的輸出 gate（g_proj）；MoE 的 expert 疊成一個 tensor
 *   - Step-5 的 full attention 層是稀疏的：indexer（權重直接放在 self_attn 下）先把 key 每 8 個 token 壓成 1 個區塊，每個 query 選 512 個區塊再做 attention
 *   - Step-5 的 SwiGLU 限制 gate 和 up 的大小（swiglu_limits），MTP 接在最後一層後面
 */
import { grp, op, par, res, root } from "../lib/graph/ir.js";
import { attnGrp, embedding, gatedMlp, layerStack, lin, lmHead, normGrp } from "../lib/graph/blocks.js";
import { makeKv } from "../lib/kvcache.js";
import { k } from "../lib/keypointTopics.js";

/* Step-5 的區塊稀疏索引：依 Step-5-Preview 的 inference/kernel.py */
function regionIndexer(s, x, p) {
  const [B, T, H] = x, { heads, dim, rope, topk, region, groups } = s.sparse, G = `T/${region}`, h = [B, T, heads, dim], key = [B, T, dim];
  return grp("Region Indexer", { kind: "attn", shape: [B, T, `min(T,${topk * region})`],
    sub: `${heads} heads × ${dim} 維 · 每 ${region} 個 token 併成 1 個區塊 · 選 ${topk} 個區塊 = ${topk * region} token` }, [
    par([
      { label: "Q", c: [lin("sparse_indexer_q", p + ".sparse_indexer_q", H, heads * dim, x, false), normGrp(s, "Query RMSNorm", p + ".sparse_indexer_q_norm", h),
        op(`RoPE（前 ${rope} 維）`, { kind: "rope", shape: h })] },
      { label: "K", c: [lin("sparse_indexer_k", p + ".sparse_indexer_k", H, dim, x, false), normGrp({ norm: "layer", eps: s.eps }, "Key LayerNorm", p + ".sparse_indexer_k_norm", key),
        op(`RoPE（前 ${rope} 維）`, { kind: "rope", shape: key })] },
      { label: "Z", c: [lin("sparse_indexer_z", p + ".sparse_indexer_z", H, dim, x, false)] },
      { label: "權重", c: [lin("sparse_indexer_w", p + ".sparse_indexer_w", H, heads, x, false)] },
    ]),
    op(`每 ${region} 個 token 加權平均成 1 個 key`, { kind: "ew", shape: [B, G, dim], sub: "區塊內逐維 softmax(z) 當權重" }),
    op("Σ_h w_h · ReLU(q_h · k̄)", { kind: "mm", shape: [B, T, groups, G], sub: `${heads} 個 indexer head 分給 ${groups} 組 KV head，每組各自選區塊`, w: [[p + ".ssmax_s", [s.nh]]] }),
    op(`選 top-${topk} 區塊 → 展開成 token`, { kind: "sh", shape: [B, T, `min(T,${topk * region})`], sub: "目前這個還沒滿的區塊一定會看；ssmax_s 有存在 checkpoint，官方的推論程式沒有用到" }),
  ]);
}

export default {
  id: "step3p5",
  name: "Step 3.5 / Step-5",
  modelTypes: ["step3p5", "step5"],
  spec(c, cfg, { mt }) {
    const sp = mt === "step5" && c.sparse_config?.enabled ? c.sparse_config : null;
    const clamps = [...new Set((c.swiglu_limits ?? []).filter(Boolean))];
    const routed = new Set(c.moe_layers_enum.split(",").map(Number));
    const layerTypes = c.layer_types.slice(0, c.num_hidden_layers);
    return { H: c.hidden_size, L: c.num_hidden_layers, I: c.intermediate_size, V: c.vocab_size,
      nh: c.num_attention_heads, nkv: c.num_attention_groups, hd: c.head_dim, maxPos: c.max_position_embeddings,
      localHeads: c.attention_other_setting.num_attention_heads, localKv: c.attention_other_setting.num_attention_groups,
      norm: "rms", eps: c.rms_norm_eps ?? 1e-5, centeredNorm: c.zero_centered ?? mt === "step5", qkNorm: c.use_qk_norm ?? mt === "step5",   // Step-5 的 config 沒寫這兩項，依 modeling_step5.py
      tie: c.tie_word_embeddings, act: "silu", sliding: c.sliding_window, layerTypes,
      ropeTheta: c.rope_theta, ropeType: c.rope_scaling?.rope_type, ropeScalingTypes: c.yarn_only_types,
      rotaryFactors: c.partial_rotary_factors, attnGate: c.use_head_wise_attn_gate, routerBias: c.use_moe_router_bias,
      ffnTypes: layerTypes.map((_, i) => routed.has(i) ? "moe" : "dense"),
      sparse: sp && { heads: sp.sparse_indexer_num_heads, dim: sp.proxy_dim, rope: sp.sparse_indexer_use_rope ? sp.sparse_indexer_rope_dim : 0, topk: sp.topk, region: sp.region_block_size, groups: sp.num_provider_groups },
      fp32Residual: c.fp32_residual_connection,
      gluClamp: clamps.length === 1 ? clamps[0] : null,
      mtp: c.num_nextn_predict_layers ?? 0,
      moe: { E: c.moe_num_experts, k: c.moe_top_k, I: c.moe_intermediate_size, sharedI: c.share_expert_dim,
        router: c.moe_router_activation, normTopk: c.norm_expert_weight, scale: c.moe_router_scaling_factor } };
  },
  build(s) {
    const x = ["B", "T", s.H], { E, I, k, sharedI } = s.moe;
    const keys = s.layerTypes.map((type, i) => [type, s.ffnTypes[i], s.ropeTheta[i], s.rotaryFactors[i]].join("|"));
    const layer = (key, start, count, index) => {
      const [type, ffn] = key.split("|"), local = type === "sliding_attention";
      const p = `model.layers.${index}`, m = p + ".moe", routed = ["B", "T", k];
      const a = { ...s, nh: local ? s.localHeads : s.nh, nkv: local ? s.localKv : s.nkv,
        sliding: local ? s.sliding : null, ropeTheta: s.ropeTheta[start],
        ropeType: s.ropeScalingTypes.includes(type) ? s.ropeType : null };
      return grp(local ? "Decoder Layer（local）" : "Decoder Layer（global）", { kind: "layer", shape: x, repeat: count, rvar: "i" }, [
        res(normGrp(s, "RMSNorm", p + ".input_layernorm", x),
          attnGrp(a, x, { P: p + ".self_attn", names: { q: "q_proj", k: "k_proj", v: "v_proj", o: "o_proj" },
            bias: {}, rope: true, causal: true, rotaryDim: s.hd * s.rotaryFactors[start],
            attnGate: s.attnGate ? a.nh : 0, attnGateName: "g_proj",
            ...(s.sparse && !local ? { indexer: regionIndexer(s, x, p + ".self_attn"), keys: `min(T,${s.sparse.topk * s.sparse.region})`, title: "Sparse GQA" } : {}) })),
        res(normGrp(s, "RMSNorm", p + ".post_attention_layernorm", x), ffn === "dense"
          ? gatedMlp(s, x, p + ".mlp", s.I)
          : grp("MoE", { kind: "mlp", shape: x }, [
            lin("router", m + ".gate", s.H, E, x, false),
            op("sigmoid → top-k", { kind: "sm", shape: routed, w: s.routerBias ? [[m + ".router_bias", [E]]] : undefined }),
            op("Gate / up projections", { kind: "mm", shape: [...routed, I],
              w: [[m + ".gate_proj.weight", [E, I, s.H]], [m + ".up_proj.weight", [E, I, s.H]]] }),
            op("SwiGLU", { kind: "ew", shape: [...routed, I], sub: s.gluClamp ? `gate 上限 ${s.gluClamp}，up 限制在 ±${s.gluClamp}` : undefined }),
            op("down_proj", { kind: "mm", shape: [...routed, s.H], w: [[m + ".down_proj.weight", [E, s.H, I]]] }),
            gatedMlp(s, x, p + ".share_expert", sharedI, null, "Shared Expert"),
            op("加權相加", { kind: "ew", shape: x }),
          ])),
      ]);
    };
    return root(op("input_ids", { kind: "io", shape: ["B", "T"] }), embedding(s, x, "model.embed_tokens.weight"),
      layerStack(keys, layer, { x }), normGrp(s, "Final RMSNorm", "model.norm", x), lmHead(s, x),
      op("logits", { kind: "io", shape: ["B", "T", s.V] }),
      s.mtp && op(`MTP 模組 × ${s.mtp}`, { kind: "io", sub: "speculative decoding 用，接在最後一層後面，未畫出" }));
  },
  kv(s) {
    const local = s.layerTypes.filter(type => type === "sliding_attention").length;
    return makeKv([
      { name: "Full attention", layers: s.L - local, elems: 2 * s.nkv * s.hd, what: "K + V" },
      s.sparse && { name: "區塊索引 key", layers: s.L - local, elems: s.sparse.dim / s.sparse.region, what: `每 ${s.sparse.region} 個 token 一個 ${s.sparse.dim} 維的 key` },
      { name: "Sliding window", layers: local, elems: 2 * s.localKv * s.hd, what: "K + V", window: s.sliding },
    ]);
  },
  keyPoints(s) {
    if (!s.sparse) return {};
    const { topk, region, groups } = s.sparse, full = s.layerTypes.filter(t => t !== "sliding_attention").length;
    return { infer: [
      k("mem", `${s.L} 層裡只有 ${full} 層要存完整的 KV cache，其他 ${s.L - full} 層是 sliding window ${s.sliding}；而且 ${s.nh} 個 Q head 只用 ${s.nkv} 組 KV。`),
      k("ctx", `Full attention 層先選 ${topk} 個區塊（每塊 ${region} 個 token），每個 query 最多看約 ${(topk * region).toLocaleString("en-US")} 個 token；${groups} 組 KV head 各自選不同的區塊。`),
      k("cost", `MoE：${s.moe.E} 選 ${s.moe.k}，加 1 個 shared expert。`),
    ], train: [
      s.gluClamp && k("stable", `所有 SwiGLU 都限制 gate ≤ ${s.gluClamp}、up 在 ±${s.gluClamp} 之間，expert 用 FP8 計算時數值不會超出範圍。`),
      s.fp32Residual && k("stable", "Residual 用 FP32 累加，層數多時誤差比較小。"),
      k("arch", "Attention 的輸出每個 head 乘一個 sigmoid gate，可以整個 head 一起關掉。"),
    ].filter(Boolean) };
  },
};
