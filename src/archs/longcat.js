/*
 * LongCat 2.x（config 的 model_type 是 pro_v）：
 *   - 一層裡有兩組 attention + dense FFN；MoE 只有一個，和第一組的 FFN 吃同樣的輸入，輸出到整層最後才加回（MoE 可以和第二組平行算）
 *   - expert 裡有一部分是 identity expert：直接把輸入傳出去，不用計算；router 選到越多，這個 token 越省
 *   - DSA：每層只有第一組 attention 有 indexer，第二組沿用選好的 token
 *   - n-gram embedding：把每個位置和前面幾個 token 雜湊到 16 張大表，查出來的向量投影後和 token embedding 合併
 */
import { grp, op, res, root } from "../lib/graph/ir.js";
import { embedding, gatedMlp, lin, lmHead, mlaGrp, moeGrp, normGrp } from "../lib/graph/blocks.js";
import { makeKv } from "../lib/kvcache.js";
import { k } from "../lib/keypointTopics.js";

export default {
  id: "longcat",
  name: "LongCat",
  modelTypes: ["pro_v"],
  spec(c) {
    return { H: c.hidden_size, L: c.num_layers, I: c.ffn_hidden_size, V: c.vocab_size, nh: c.num_attention_heads, nkv: c.num_attention_heads, hd: c.qk_nope_head_dim + c.qk_rope_head_dim,
      maxPos: c.max_position_embeddings, norm: "rms", eps: c.rms_norm_eps, tie: c.tie_word_embeddings ?? false, act: c.hidden_act ?? "silu",
      ropeTheta: c.rope_theta, ropeType: c.rope_scaling?.rope_type,
      mla: { qRank: c.q_lora_rank, kvRank: c.kv_lora_rank, nope: c.qk_nope_head_dim, rotary: c.qk_rope_head_dim, value: c.v_head_dim, scaleLatent: c.mla_scale_q_lora },
      dsa: { heads: c.index_n_heads, width: c.index_head_dim, topk: c.index_topk, keyNorm: c.index_k_norm_type,
        always: c.index_local_tokens && `最近 ${c.index_local_tokens} 個和開頭 ${c.index_init_tokens} 個 token 一定讀` },
      ngram: { tables: (c.oe_neighbor_num - 1) * c.oe_split_num, rows: Math.ceil(c.vocab_size * c.oe_vocab_size_ratio), dim: 512, max: c.oe_neighbor_num, split: c.oe_split_num },
      moe: { E: c.n_routed_experts, zero: c.zero_expert_num, k: c.moe_topk, I: c.expert_ffn_hidden_size, router: "softmax", scale: c.routed_scaling_factor, auxCoef: null,
        routerPath: ".router.classifier", correctionBias: true, correctionPath: ".router.e_score_correction_bias", correctionShape: [c.n_routed_experts + c.zero_expert_num] },
      mtp: c.mtp_num_layers ?? 0 };
  },
  build(s) {
    const x = ["B", "T", s.H], P = "model.layers.{i}", n = s.ngram, low = ["B", "T", n.tables, n.dim];
    const half = i => [
      res(normGrp(s, "RMSNorm", `${P}.input_layernorm.${i}`, x), mlaGrp(s, x, `${P}.self_attn.${i}`, { dsa: { ...s.dsa, reuse: i > 0 } })),
      res(normGrp(s, "RMSNorm", `${P}.post_attention_layernorm.${i}`, x),
        i === 0 && moeGrpAside(s, x, P),
        gatedMlp(s, x, `${P}.mlps.${i}`, s.I)),
    ];
    return root(op("input_ids", { kind: "io", shape: ["B", "T"] }), embedding(s, x, "model.embed_tokens.weight"),
      grp("N-gram Embedding", { kind: "emb", shape: x, sub: `2～${n.max}-gram，每種 ${n.split} 張表，共 ${n.tables} 張` }, [
        op("把最近幾個 token 雜湊成列號", { kind: "sh", shape: ["B", "T", n.tables] }),
        op("查表", { kind: "emb", shape: low, sub: `每張約 ${n.rows} × ${n.dim}`,
          w: Array.from({ length: n.tables }, (_, i) => [`model.oe_embed_tokens${i}.weight`, [n.rows + 2 * i, n.dim]]) }),
        op("各自投影", { kind: "mm", shape: ["B", "T", n.tables, s.H], sub: `Linear ${n.dim} → ${s.H}`,
          w: Array.from({ length: n.tables }, (_, i) => [`model.oe_embed_proj${i}.weight`, [s.H, n.dim]]) }),
        op("和 token embedding 合併", { kind: "ew", shape: x })]),
      grp("Decoder Layer", { kind: "layer", shape: x, repeat: s.L, rvar: "i", sub: "2 組 attention + FFN，共用 1 個 MoE" }, [
        ...half(0), ...half(1), op("+ MoE 輸出", { kind: "ew", shape: x, from: ["同一層的 MoE"] })]),
      normGrp(s, "Final RMSNorm", "model.norm", x), lmHead(s, x), op("logits", { kind: "io", shape: ["B", "T", s.V] }),
      s.mtp && op(`MTP 模組 × ${s.mtp}`, { kind: "io", sub: "speculative decoding 用，權重另存在 model.mtp.*（含自己的 n-gram 表），未畫出" }));
  },
  kv(s) {
    return makeKv([
      { name: "MLA", layers: 2 * s.L, elems: s.mla.kvRank + s.mla.rotary, what: `壓縮 KV ${s.mla.kvRank} + 位置 key ${s.mla.rotary}（每層 2 組 attention）` },
      { name: "DSA indexer", layers: s.L, elems: s.dsa.width, what: "每個 token 的索引 key" },
    ], [], { full: 4 * 2 * s.L * s.nh * s.hd });
  },
  keyPoints(s) {
    const { E, zero, k: top } = s.moe, n = s.ngram;
    return { infer: [
      k("cost", `Router 從 ${E + zero} 個 expert 選 ${top} 個，其中 ${zero} 個是 identity expert，不用計算，所以每個 token 的計算量會變動。`),
      k("cost", `每個 query 最多讀 ${s.dsa.topk} 個 token；一層的兩組 attention 共用同一次選擇，indexer 只算一次。`),
      k("mem", `${n.tables} 張 n-gram 表共 ${(n.tables * n.rows * n.dim / 1e9).toFixed(0)}B 參數，但每個 token 只查 ${n.tables} 列，可以放在 CPU 記憶體。`),
      k("arch", "MoE 的輸出到整層最後才加回，expert 的跨機器通訊可以和第二組 attention 同時進行。"),
    ], train: [k("stable", "Router 的偏差只影響選哪些 expert，用來平衡負載。")] };
  },
};

/** MoE 從主流程分出去：和 dense FFN 吃同樣的輸入，輸出留到整層最後 */
function moeGrpAside(s, x, P) {
  const g = moeGrp(s, x, P + ".mlp");
  return { ...g, sub: `${g.sub} · 和下面的 dense FFN 同時算`, to: ["整層最後的相加"] };
}
