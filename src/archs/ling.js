/*
 * Ling 3.x（bailing_hybrid；多模態版外層是 bailing_moe_v3_vl）：
 *   - 每 layer_group_size 層的最後 1 層是 MLA（有 RoPE），其他層是 Kimi Delta Attention；最後不滿一組的層也是 MLA
 *   - MLA 的輸出 gate 每個 head 一個值；KDA 的 decay 和 gate 都是完整的 Linear（no_kda_lora）
 *   - MoE：sigmoid + 分組路由，偏差（gate.expert_bias）只用於選擇 expert；最後幾層的 SwiGLU 有上限（expert_swiglu_limit_list）
 *   - 權重名稱：attention 不是 self_attn，embedding 是 word_embeddings，MLA 的輸出投影叫 dense
 */
import { grp, op, renamePaths, res, root } from "../lib/graph/ir.js";
import { embedding, gatedMlp, layerStack, lmHead, mlaGrp, moeGrp, normGrp } from "../lib/graph/blocks.js";
import { makeKv } from "../lib/kvcache.js";
import { k } from "../lib/keypointTopics.js";
import { delta } from "./kdaHybrid.js";

/* [0,0,…,10,10] → { from: 起始層, values: [10] }；全部是 0 時是 null */
const limits = list => {
  const from = (list ?? []).findIndex(Boolean);
  return from < 0 ? null : { from, values: [...new Set(list.slice(from).filter(Boolean))] };
};
const limitText = l => l && `第 ${l.from + 1} 層起 ±${l.values.join(" / ")}`;

export default {
  id: "ling",
  name: "Ling（KDA + MLA）",
  modelTypes: ["bailing_hybrid"],
  spec(c, cfg) {
    const L = c.num_hidden_layers, group = c.layer_group_size, I = c.moe_intermediate_size, heads = c.num_attention_heads;
    const lora = c.no_kda_lora === false || !!c.use_kda_lora;
    return { H: c.hidden_size, L, I: c.intermediate_size, V: c.vocab_size, nh: heads, nkv: c.num_key_value_heads, hd: c.head_dim, maxPos: c.max_position_embeddings,
      norm: "rms", eps: c.rms_norm_eps, tie: c.tie_word_embeddings ?? cfg.tie_word_embeddings ?? false, act: c.hidden_act ?? "silu",
      ropeTheta: c.rope_theta, mrope: c.mrope_section ? { section: c.mrope_section } : undefined,
      layerTypes: Array.from({ length: L }, (_, i) => (i + 1) % group === 0 || i >= Math.floor(L / group) * group ? "mla_attention" : "linear_attention"),
      ffnTypes: Array.from({ length: L }, (_, i) => i < c.first_k_dense_replace ? "dense" : "moe"),
      mla: { qRank: c.q_lora_rank, kvRank: c.kv_lora_rank, nope: c.qk_nope_head_dim, rotary: c.use_mla_nope ? 0 : c.qk_rope_head_dim, value: c.v_head_dim },
      gate: c.gated_attention_proj_granularity_type ?? null,
      delta: { heads, dim: c.head_dim, kernel: c.short_conv_kernel_size, fullGate: !lora, fullDecay: !lora, perHeadDecay: true, lower: c.kda_lower_bound },
      limit: limits(c.expert_swiglu_limit_list), sharedLimit: limits(c.share_expert_swiglu_limit_list),
      moe: { E: c.num_experts, k: c.num_experts_per_tok, I, sharedI: c.moe_shared_expert_intermediate_size ?? I * (c.num_shared_experts ?? 1), sharedN: c.num_shared_experts ?? 1,
        sharedName: ".shared_experts", sharedGate: false, router: c.score_function ?? "sigmoid", normTopk: c.norm_topk_prob ?? true,
        nGroup: c.n_group, topkGroup: c.topk_group, scale: c.routed_scaling_factor, auxCoef: null,
        correctionBias: c.moe_router_enable_expert_bias ?? true, correctionPath: ".gate.expert_bias" } };
  },
  build(s) {
    const x = ["B", "T", s.H];
    const layer = (key, start, count, index) => {
      const [type, ffn] = key.split("|"), P = `model.layers.${index}`, linear = type === "linear_attention", A = P + ".attention";
      const mixer = linear ? delta(s, x, A) : mlaGrp(s, x, A, { outputGate: !!s.gate, gatePerHead: s.gate === "head_wise", gateSub: s.gate === "head_wise" ? "每個 head 一個值" : undefined });
      if (!linear) renamePaths(mixer, p => p.replace(/\.o_proj\./, ".dense."));
      return grp(linear ? "KDA Decoder Layer" : "MLA Decoder Layer", { kind: "layer", shape: x, repeat: count, rvar: "i", sub: count === 1 ? `第 ${start + 1} 層` : undefined }, [
        res(normGrp(s, "RMSNorm", P + ".input_layernorm", x), mixer),
        res(normGrp(s, "RMSNorm", P + ".post_attention_layernorm", x), ffn === "dense" ? gatedMlp(s, x, P + ".mlp", s.I) : moeGrp(s, x, P + ".mlp")),
      ]);
    };
    return root(op("input_ids", { kind: "io", shape: ["B", "T"] }), embedding(s, x, "model.word_embeddings.weight"),
      layerStack(s.layerTypes.map((t, i) => `${t}|${s.ffnTypes[i]}`), layer, { x }),
      normGrp(s, "Final RMSNorm", "model.norm", x), lmHead(s, x), op("logits", { kind: "io", shape: ["B", "T", s.V] }));
  },
  kv(s) {
    const linear = s.layerTypes.filter(t => t === "linear_attention").length, { heads, dim, kernel } = s.delta;
    return makeKv([{ name: "MLA", layers: s.L - linear, elems: s.mla.kvRank + s.mla.rotary, what: `壓縮 KV ${s.mla.kvRank} + 位置 key ${s.mla.rotary}` }],
      [{ name: "KDA", layers: linear, bytes: 4 * heads * dim ** 2 + 6 * heads * dim * (kernel - 1), what: "FP32 delta state + BF16 Short Convolution" }]);
  },
  keyPoints(s) {
    const linear = s.layerTypes.filter(t => t === "linear_attention").length, m = s.moe;
    return { infer: [
      k("mem", `${s.L} 層裡有 ${linear} 層 Kimi Delta Attention，狀態大小固定；只有 ${s.L - linear} 層 MLA 的 KV cache 會隨 context 變長。`),
      k("cost", `MoE：先從 ${m.nGroup} 組 expert 選 ${m.topkGroup} 組，再從裡面選 ${m.k} 個（共 ${m.E} 個），加 1 個 shared expert。`),
      k("arch", "MLA 的輸出 gate 每個 head 只有一個值，可以整個 head 一起關掉。"),
    ], train: [
      k("stable", "Router 用 sigmoid，偏差只影響選哪些 expert，不影響 expert 的權重。"),
      (s.limit || s.sharedLimit) && k("stable", `最後幾層的 SwiGLU 限制 gate 和 up 的大小（${[s.limit && `expert ${limitText(s.limit)}`, s.sharedLimit && `shared ${limitText(s.sharedLimit)}`].filter(Boolean).join("；")}），避免少數 expert 輸出太大的數值。`),
      s.delta.lower != null && k("stable", `KDA 的 decay（log）不低於 ${s.delta.lower}，記憶不會一次全部忘掉。`),
    ].filter(Boolean) };
  },
};
