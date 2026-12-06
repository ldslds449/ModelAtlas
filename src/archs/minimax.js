import { grp, op, res, root } from "../lib/graph/ir.js";
import { attnGrp, embedding, gatedMlp, layerStack, lin, lmHead, moeGrp, normGrp } from "../lib/graph/blocks.js";
import { makeKv } from "../lib/kvcache.js";

function lightning(s, x, p) {
  const width = s.nh * s.hd, y = ["B", "T", width];
  return grp("Lightning Attention", { kind: "attn", shape: x }, [
    lin("qkv_proj", p + ".qkv_proj", s.H, 3 * width, x, false),
    op("SiLU → 分開 Q、K、V", { kind: "ew", shape: ["B", "T", s.nh, s.hd] }),
    op("依 head 衰減並累加 KᵀV", { kind: "mm", shape: ["B", s.nh, s.hd, s.hd] }),
    op("Q 讀取累積狀態", { kind: "mm", shape: y }),
    normGrp(s, "RMSNorm", p + ".norm", y),
    lin("output_gate", p + ".output_gate", s.H, width, x, false),
    op("× sigmoid(gate)", { kind: "ew", shape: y }),
    lin("out_proj", p + ".out_proj", width, s.H, y, false),
  ]);
}

function sparseIndex(s, x, p) {
  const { heads, dim, blocks, size, local } = s.index;
  return grp("Sparse Block Indexer", { kind: "attn", shape: ["B", "T", blocks] }, [
    lin("index_q_proj", p + ".index_q_proj", s.H, heads * dim, x, false),
    normGrp(s, "RMSNorm", p + ".index_q_norm", ["B", "T", heads, dim]),
    lin("index_k_proj", p + ".index_k_proj", s.H, dim, x, false),
    normGrp(s, "RMSNorm", p + ".index_k_norm", ["B", "T", dim]),
    op("區塊分數與 causal top-k", { kind: "sm", shape: ["B", "T", blocks],
      sub: `每區塊 ${size} 個 token，保留 ${local} 個局部區塊` }),
  ]);
}

export default {
  id: "minimax-hybrid", name: "MiniMax M1 / M3", modelTypes: ["minimax_m1", "minimax_m3_vl"],
  spec(c, cfg, { mt }) {
    const m1 = mt === "minimax_m1", sparse = c.sparse_attention_config;
    return { m1, H: c.hidden_size, V: c.vocab_size, L: c.num_hidden_layers,
      I: c.dense_intermediate_size ?? c.intermediate_size, nh: c.num_attention_heads,
      nkv: c.num_key_value_heads, hd: c.head_dim, eps: c.rms_norm_eps, norm: "rms", tie: c.tie_word_embeddings,
      qkNorm: c.use_qk_norm, centeredNorm: c.use_gemma_norm, ropeTheta: c.rope_theta, rotaryDim: c.rotary_dim,
      maxPos: c.max_position_embeddings, act: "silu", swigluLimit: c.swiglu_limit, swigluAlpha: c.swiglu_alpha,
      postNorm: c.postnorm, fullAlpha: c.layernorm_full_attention_alpha, linearAlpha: c.layernorm_linear_attention_alpha,
      ffnAlpha: c.layernorm_mlp_alpha, fullBeta: c.layernorm_full_attention_beta, linearBeta: c.layernorm_linear_attention_beta,
      ffnBeta: c.layernorm_mlp_beta,
      layerTypes: m1 ? c.attn_type_list.map(t => t ? "full_attention" : "lightning_attention")
        : sparse.sparse_attention_freq.map(t => t ? "minimax_sparse_attention" : "full_attention"),
      ffnTypes: m1 ? null : c.moe_layer_freq.map(t => t ? "moe" : "dense"),
      index: sparse && { heads: sparse.sparse_num_index_heads, dim: sparse.sparse_index_dim,
        blocks: sparse.sparse_topk_blocks, size: sparse.sparse_block_size, local: sparse.sparse_local_block },
      moe: { E: c.num_local_experts, k: c.num_experts_per_tok, I: c.intermediate_size,
        mixtral: true, sharedName: ".shared_experts", sharedI: c.shared_intermediate_size || 0,
        router: c.scoring_func ?? "softmax", normTopk: true, correctionBias: c.use_routing_bias } };
  },
  build(s) {
    const x = ["B", "T", s.H], keys = s.layerTypes.map((type, i) => type + "|" + (s.ffnTypes?.[i] ?? "moe"));
    const layer = (key, start, count, index) => {
      const [type, ff] = key.split("|"), p = `model.layers.${index}`, a = p + ".self_attn";
      const linear = type === "lightning_attention", sparse = type === "minimax_sparse_attention";
      const attn = linear ? lightning(s, x, a) : attnGrp(s, x, {
        P: a, names: { q: "q_proj", k: "k_proj", v: "v_proj", o: "o_proj" },
        bias: {}, rope: true, causal: true, rotaryDim: s.rotaryDim,
        scoreBias: sparse && sparseIndex(s, x, a),
        mask: sparse ? ["+ sparse block mask", "只讀取索引選出的區塊與局部區塊"] : null,
      });
      const mlp = ff === "moe" ? moeGrp(s, x, p + ".mlp") : gatedMlp(s, x, p + ".mlp", s.I);
      const normAttn = normGrp(s, "RMSNorm", p + ".input_layernorm", x);
      const normMlp = normGrp(s, "RMSNorm", p + ".post_attention_layernorm", x);
      const scale = (alpha, beta) => op("縮放 residual 與子層輸出", { kind: "ew", shape: x, sub: `α = ${alpha} · β = ${beta}` });
      return grp(linear ? "Lightning Decoder Layer" : sparse ? "Sparse Decoder Layer" : "Decoder Layer",
        { kind: "layer", shape: x, repeat: count, rvar: "i" }, s.m1 ? [
          s.postNorm ? [normAttn, res(attn, scale(linear ? s.linearAlpha : s.fullAlpha, linear ? s.linearBeta : s.fullBeta))]
            : res(normAttn, attn, scale(linear ? s.linearAlpha : s.fullAlpha, linear ? s.linearBeta : s.fullBeta)),
          s.postNorm ? [normMlp, res(mlp, scale(s.ffnAlpha, s.ffnBeta))]
            : res(normMlp, mlp, scale(s.ffnAlpha, s.ffnBeta)),
        ] : [res(normAttn, attn), res(normMlp, mlp)]);
    };
    return root(op("input_ids", { kind: "io", shape: ["B", "T"] }),
      embedding(s, x, "model.embed_tokens.weight"), layerStack(keys, layer, { x }),
      normGrp(s, "Final RMSNorm", "model.norm", x), lmHead(s, x),
      op("logits", { kind: "io", shape: ["B", "T", s.V] }));
  },
  kv(s) {
    const linear = s.layerTypes.filter(t => t === "lightning_attention").length;
    const sparse = s.layerTypes.filter(t => t === "minimax_sparse_attention").length;
    return makeKv([
      { name: "K、V", layers: s.L - linear, elems: 2 * s.nkv * s.hd, what: "K + V" },
      { name: "索引 key", layers: sparse, elems: s.index?.dim, what: "每個 token 的區塊索引 key" },
    ], [{ name: "Lightning Attention", layers: linear, bytes: 4 * s.nh * s.hd ** 2, what: "FP32 KᵀV 狀態" }]);
  },
  sections: s => [
    ["架構", [["層數", s.L], ["hidden", s.H], ["詞表", s.V]]],
    ["Attention", [["類型", s.m1 ? "Lightning Attention + 因果 GQA" : "因果 GQA + 區塊稀疏注意力"],
      ["位置編碼", s.m1 ? "GQA 使用部分 RoPE，Lightning 使用逐 head 衰減" : "部分 RoPE"],
      s.index && ["區塊索引", `每區塊 ${s.index.size} 個 token，最多選 ${s.index.blocks} 個區塊`]]],
    ["FFN", [["MoE 路由", `${s.moe.E} 選 ${s.moe.k}`], ["Expert 寬度", s.moe.I]]],
  ],
};
