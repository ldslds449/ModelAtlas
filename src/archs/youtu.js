/*
 * Youtu-VL MoE（youtu_vl_moe）：
 *   - 4 條 residual stream，用 Gated Residual 讀寫（和 Qwen4 相同，沒有 input / post norm）
 *   - linear_attention_pattern：1 = Kimi Delta Attention（QKV 合併），0 = 稀疏 MLA（NoPE、每個 head 一個輸出 gate、DSA 索引）
 *   - MoE 的 router 用 quantile balancing：文字和圖片各有一組只用於選擇 expert 的偏差（gate.qb_beta），shared expert 也分文字 / 圖片兩個
 *   - ple_layer_ids 指定的層（從 1 起算）前面加 n-gram embedding（查表的權重是 FP8）
 */
import { grp, op, res, root } from "../lib/graph/ir.js";
import { embedding, gatedMlp, layerStack, lmHead, mlaGrp, moeGrp } from "../lib/graph/blocks.js";
import { makeKv } from "../lib/kvcache.js";
import { k } from "../lib/keypointTopics.js";
import { fmtP } from "../lib/format.js";
import { delta } from "./kdaHybrid.js";
import { grRead, ngramVocab, q4Ple } from "./qwen4.js";

export default {
  id: "youtu",
  name: "Youtu-VL（Gated Residual + KDA + 稀疏 MLA）",
  modelTypes: ["youtu_vl_moe"],
  spec(c) {
    const L = c.num_hidden_layers, heads = c.num_attention_heads, full = c.use_full_rank_gate, pattern = c.linear_attention_pattern;
    const byModality = c.enable_multimodal_shared_experts, ple = [...(c.ple_layer_ids ?? [])].sort((a, b) => a - b);
    return { H: c.hidden_size, L, I: c.intermediate_size, V: c.vocab_size, nh: heads, nkv: c.num_key_value_heads, hd: c.head_dim, maxPos: c.max_position_embeddings,
      norm: "rms", eps: c.rms_norm_eps, tie: c.tie_word_embeddings ?? false, act: c.hidden_act,
      situ: c.hidden_act === "situ" ? { beta: c.activation_situ_beta, linear: c.activation_situ_linear_beta } : null,
      layerTypes: Array.from({ length: L }, (_, i) => pattern[i % pattern.length] ? "linear_attention" : "deepseek_sparse_attention"),
      ffnTypes: Array.from({ length: L }, (_, i) => i < c.first_k_dense_replace ? "dense" : "moe"),
      hc: c.gr_stream_count, hcRank: c.gr_lowrank,
      mla: { qRank: c.q_lora_rank, kvRank: c.kv_lora_rank, nope: c.qk_nope_head_dim, rotary: c.qk_rope_head_dim, value: c.v_head_dim },
      nope: c.mla_rope_type === "nope", headGate: c.mla_output_gate_type === "head_wise",
      dsa: { heads: c.index_n_heads, width: c.index_head_dim, topk: c.index_topk },
      delta: { heads, dim: c.head_dim, kernel: c.short_conv_kernel_size, fullGate: full, perHeadDecay: true, fusedQkv: true, outNames: ["out_norm", "out_proj"], lower: c.kda_gate_lower_bound },
      moe: { E: c.n_routed_experts, k: c.num_experts_per_tok, I: c.moe_intermediate_size, sharedI: c.moe_shared_experts_intermediate_size, sharedN: c.n_shared_experts, sharedName: ".shared_experts", sharedGate: false,
        sharedByModality: byModality ? [["text", "文字"], ["vision", "圖片"]] : null, router: "sigmoid", normTopk: c.norm_topk_prob, nGroup: null, topkGroup: null, scale: c.routed_scaling_factor, auxCoef: null,
        correctionBias: true, correctionPath: ".gate.qb_beta", correctionShape: c.moe_router_modality_aware_expert_bias ? [2, c.n_routed_experts] : undefined },
      ple, pleDim: c.ple_embed_dim, pleConv: c.ple_conv_kernel_size, ngram: c.ple_ngram_size, headsPerNgram: c.ple_heads_per_ngram,
      ngramBase: c.ple_ngram_vocab_size_base, ngramDiv: c.ple_vocab_size_divisor, pleTable: "engram_embedding" };
  },
  build(s) {
    const x = ["B", "T", s.H], streams = ["B", "T", `${s.hc}×${s.H}`];
    const write = () => op("GR Write", { kind: "ew", shape: streams, sub: "R_i ← R_i + s_i · y（每條 stream 各自倍率）" });
    const layer = (key, start, count, index) => {
      const [type, ffn] = key.split("|"), P = `model.layers.${index}`, linear = type === "linear_attention", ple = s.ple.indexOf(start + 1);
      const mixer = linear ? delta(s, x, P + ".self_attn")
        : mlaGrp(s, x, P + ".self_attn", { rope: !s.nope, outputGate: true, gatePerHead: s.headGate, gateSub: s.headGate ? "每個 head 一個值" : undefined, dsa: s.dsa });
      return grp(linear ? "KDA Decoder Layer" : "Sparse MLA Decoder Layer", { kind: "layer", shape: streams, repeat: count, rvar: "i",
        sub: count === 1 ? `第 ${start + 1} 層${ple >= 0 ? " · 含 N-gram Embedding" : ""}` : undefined }, [
        ple >= 0 && res(q4Ple(s, start, ple, x)),
        res(grRead(s, P + ".attn_hyper_connection", x, "GR Read", true), mixer, write()),
        res(grRead(s, P + ".mlp_hyper_connection", x, "GR Read", true), ffn === "dense" ? gatedMlp(s, x, P + ".mlp", s.I) : moeGrp(s, x, P + ".mlp"), write()),
      ]);
    };
    return root(op("input_ids", { kind: "io", shape: ["B", "T"] }), embedding(s, x, "model.embed_tokens.weight"),
      op(`複製成 ${s.hc} 條 residual stream`, { kind: "sh", shape: streams, sub: "Gated Residual 的展開" }),
      layerStack(s.layerTypes.map((t, i) => `${t}|${s.ffnTypes[i]}`), layer, { x: streams, special: new Set(s.ple.map(i => i - 1)) }),
      grRead(s, "model.hyper_connection_mixer", x, "GR Mixer", false), lmHead(s, x), op("logits", { kind: "io", shape: ["B", "T", s.V] }));
  },
  kv(s) {
    const linear = s.layerTypes.filter(t => t === "linear_attention").length, { heads, dim, kernel } = s.delta;
    return makeKv([
      { name: "MLA", layers: s.L - linear, elems: s.mla.kvRank + s.mla.rotary, what: `壓縮 KV ${s.mla.kvRank} + 共用 key ${s.mla.rotary}` },
      { name: "DSA indexer", layers: s.L - linear, elems: s.dsa.width, what: "每個 token 的索引 key" },
    ], [{ name: "KDA", layers: linear, bytes: 4 * heads * dim ** 2 + 6 * heads * dim * (kernel - 1), what: "FP32 delta state + BF16 Short Convolution" }]);
  },
  keyPoints(s) {
    const linear = s.layerTypes.filter(t => t === "linear_attention").length, table = s.ple.reduce((a, _, i) => a + ngramVocab(s, i) * s.pleDim / ((s.ngram - 1) * s.headsPerNgram), 0);
    return { infer: [
      k("mem", `${s.L} 層裡有 ${linear} 層 Kimi Delta Attention（狀態大小固定），只有 ${s.L - linear} 層稀疏 MLA 要存 KV cache。`),
      k("ctx", `稀疏 MLA 用索引器選 token，每個 query 最多看 ${s.dsa.topk} 個；MLA 沒有位置編碼，順序由 KDA 層提供。`),
      s.moe.sharedByModality && k("arch", "MoE 有兩個 shared expert：文字 token 走文字的、圖片 token 走圖片的；routed expert 兩種 token 共用。"),
      table && k("mem", `第 ${s.ple.join("、")} 層有 N-gram Embedding，查表參數 ${fmtP(table)}（FP8）；圖片 token 不查表。`),
    ].filter(Boolean), train: [
      k("stable", `Quantile balancing：文字和圖片各有一組 expert 偏差，加在 sigmoid 分數上再選 ${s.moe.k} 個，讓兩種 token 都平均用到 ${s.moe.E} 個 expert；權重用沒加偏差的分數。`),
      k("stable", `Gated Residual 用 ${s.hc} 條 stream 取代一般的 residual 和 pre-norm。`),
      s.situ && k("stable", `SiTU-GLU 用 tanh 限制 gate（±${s.situ.beta}）和 up（±${s.situ.linear}），FFN 的輸出不會太大。`),
    ].filter(Boolean) };
  },
};
