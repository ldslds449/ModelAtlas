/*
 * KDA（Kimi Delta Attention）+ MLA 的混合模型：
 *   kimi_k31、kimi_k3  Attention Residual（每 N 層彙整一次區塊狀態）+ Latent MoE；K3 的 MLA 看全部 token，K3.1 的 MLA 有稀疏索引
 *   glm5_next_text     mHC residual streams + 一般 MoE + 稀疏 MLA
 * delta() 也給 ling.js、youtu.js 用。
 */
import { grp, op, par, root } from "../lib/graph/ir.js";
import { embedding, gatedMlp, layerStack, lin, lmHead, mlaGrp, moeGrp, normGrp } from "../lib/graph/blocks.js";
import { makeKv } from "../lib/kvcache.js";

/* s.delta：fullGate 輸出 gate 不拆低秩；fullDecay decay 不拆低秩（f_proj）；fusedQkv 合併的 qkv_proj；perHeadDecay A_log 每個 head 一個；right 打草稿時往右看的卷積長度；outNames = [norm, 輸出投影] */
export function delta(s, x, p) {
  const { heads, dim, kernel, fullGate, fullDecay, fusedQkv, perHeadDecay = !fullGate, outNames: [normName, outName] = ["o_norm", "o_proj"] } = s.delta, width = heads * dim;
  const projected = ["B", "T", width], low = ["B", "T", dim], split = ["B", "T", heads, dim];
  return grp("Kimi Delta Attention", { kind: "attn", shape: x, sub: `線性注意力 · ${heads} heads × ${dim}` }, [
    fusedQkv ? [
      lin("qkv_proj", p + ".qkv_proj", s.H, 3 * width, x, false),
      op("Depthwise causal Conv1d + SiLU", { kind: "mm", shape: ["B", "T", 3 * width], w: [[p + ".conv1d.weight", [3 * width, 1, kernel]]] }),
      op("split → q, k, v", { kind: "sh", shape: split }),
    ] : par(["q", "k", "v"].map(name => ({
      label: name.toUpperCase(), c: [
        lin(name + "_proj", p + "." + name + "_proj", s.H, width, x, false),
        op("Depthwise causal Conv1d + SiLU", { kind: "mm", shape: projected,
          w: [[p + "." + name + "_conv1d.weight", [width, 1, kernel]]] }),
        s.delta.right && op("+ 往右看的 Depthwise Conv1d", { kind: "mm", shape: projected, sub: `只在打草稿時用，看後面 ${s.delta.right} 個 token`,
          w: [[p + "." + name + "_conv1d_right.weight", [width, 1, s.delta.right]]] }),
      ],
    }))),
    fullDecay ? lin("f_proj", p + ".f_proj", s.H, width, x, false) : [
      lin("f_a_proj", p + ".f_a_proj", s.H, dim, x, false),
      lin("f_b_proj", p + ".f_b_proj", dim, width, low, false),
    ],
    op("Forget gate", { kind: "ew", shape: split,
      w: [[p + ".dt_bias", [width]], [p + ".A_log", [perHeadDecay ? heads : dim]]] }),
    lin("b_proj", p + ".b_proj", s.H, heads, x, false),
    op("正規化 Q、K，依 decay 和 β 更新 delta state", { kind: "mm", shape: split, sub: s.delta.right ? "打草稿時再從區塊結尾往回掃一次，兩個方向相加" : undefined }),
    fullGate ? lin("g_proj", p + ".g_proj", s.H, width, x, false) : [
      lin("g_a_proj", p + ".g_a_proj", s.H, dim, x, false),
      lin("g_b_proj", p + ".g_b_proj", dim, width, low, false),
    ],
    normGrp(s, "Gated RMSNorm", `${p}.${normName}`, split),
    lin(outName, `${p}.${outName}`, width, s.H, projected, false),
  ]);
}

function latentExperts(s, x, p) {
  const { E, k, I, sharedI } = s.moe, D = s.expertWidth, z = ["B", "T", D];
  return grp("Latent MoE", { kind: "mlp", shape: x }, [
    lin("router", p + ".gate", s.H, E, x, false),
    op("sigmoid → top-k", { kind: "sm", shape: ["B", "T", k],
      w: [[p + ".gate.e_score_correction_bias", [E]]] }),
    par([
      { label: "Routed", c: [
        lin("routed_expert_down_proj", p + ".routed_expert_down_proj", s.H, D, x, false),
        s.expertNorm && normGrp(s, "RMSNorm", p + ".routed_expert_norm", z),
        gatedMlp({ ...s, H: D }, z, p + ".experts.{e}", I, { gate: "w1", down: "w2", up: "w3" },
          "Expert", { repeat: E, rvar: "e" }),
        op("依路由權重加總", { kind: "ew", shape: z }),
        lin("routed_expert_up_proj", p + ".routed_expert_up_proj", D, s.H, z, false),
      ] },
      { label: "Shared", c: [gatedMlp(s, x, p + ".shared_experts", sharedI)] },
    ]),
    op("相加", { kind: "ew", shape: x }),
  ]);
}

export default {
  id: "kda-hybrid",
  name: "KDA / Sparse MLA",
  match: (mt, c, cfg) => mt === "glm5_next_text" || ["kimi_k3", "kimi_k31"].includes(cfg.model_type),
  spec(c, cfg) {
    const kimi = /^kimi_k3/.test(cfg.model_type), d = c.linear_attn_config, ix = c.dsa_config ?? c, sparse = cfg.model_type !== "kimi_k3";   // K3 的 MLA 看全部 token
    const full = new Set(d.full_attn_layers);
    const layerTypes = c.layer_types ?? Array.from({ length: c.num_hidden_layers }, (_, i) =>
      full.has(i + 1) ? sparse ? "deepseek_sparse_attention" : "mla_attention" : "linear_attention");
    return { H: c.hidden_size, L: c.num_hidden_layers, I: c.intermediate_size, V: c.vocab_size,
      nh: c.num_attention_heads, nkv: c.num_key_value_heads, hd: c.qk_nope_head_dim + c.qk_rope_head_dim,
      maxPos: c.max_position_embeddings, norm: "rms", eps: c.rms_norm_eps, tie: c.tie_word_embeddings, act: c.hidden_act,
      situ: c.hidden_act === "situ" ? { beta: c.activation_situ_beta ?? 1, linear: c.activation_situ_linear_beta } : null,
      kimi, blockSize: c.attn_res_block_size, hc: c.hc_mult, sinkhorn: c.hc_sinkhorn_iters,
      expertWidth: c.routed_expert_hidden_size, expertNorm: c.latent_moe_use_norm,
      layerTypes, ffnTypes: layerTypes.map((_, i) => i < c.first_k_dense_replace ? "dense" : "moe"),
      indexTypes: c.indexer_types,
      mla: { qRank: c.q_lora_rank, kvRank: c.kv_lora_rank, nope: c.qk_nope_head_dim,
        rotary: c.qk_rope_head_dim, value: c.v_head_dim },
      delta: { heads: d.num_heads, dim: d.head_dim, kernel: d.short_conv_kernel_size, fullGate: d.use_full_rank_gate },
      dsa: sparse && { heads: ix.index_num_heads ?? ix.index_n_heads, width: ix.index_head_dim, topk: ix.index_topk, pool: c.index_kpool, tail: c.index_kpool_always_select_tail ?? true },
      moe: { E: c.n_routed_experts ?? c.num_experts, I: c.moe_intermediate_size,
        k: c.num_experts_per_tok ?? c.num_experts_per_token,
        sharedI: (c.n_shared_experts ?? c.num_shared_experts) * c.moe_intermediate_size,
        sharedName: ".shared_experts", router: "sigmoid", normTopk: c.norm_topk_prob ?? c.moe_renormalize,
        correctionBias: true, correctionPath: ".gate.e_score_correction_bias" } };
  },
  build(s) {
    const x = ["B", "T", s.H], streams = ["B", "T", s.hc, s.H], mix = (2 + s.hc) * s.hc;
    const residualRead = (norm, proj) => op("Attention Residual：選擇並混合區塊狀態", { kind: "attn", shape: x,
      sub: `每 ${s.blockSize} 層彙整區塊狀態`, w: [[norm + ".weight", [s.H]], [proj + ".weight", [1, s.H]]] });
    const keys = s.layerTypes.map((type, i) => [type, s.ffnTypes[i], s.indexTypes?.[i] ?? "full"].join("|"));
    const layer = (key, start, count, index) => {
      const [type, ff, ix] = key.split("|"), path = `model.layers.${index}`, attn = path + ".self_attn";
      const mixer = type === "linear_attention" ? delta(s, x, attn) : mlaGrp(s, x, attn, {
        rope: false, outputGate: s.kimi, dsa: s.dsa && { ...s.dsa, reuse: ix === "shared" },
      });
      const ffn = ff === "dense" ? gatedMlp(s, x, path + ".mlp", s.I)
        : s.kimi ? latentExperts(s, x, path + ".block_sparse_moe") : moeGrp(s, x, path + ".mlp");
      const sublayer = (name, norm, block) => {
        const normalized = normGrp(s, "RMSNorm", path + "." + norm, x);
        if (s.kimi) {
          const stem = path + (name === "attn" ? ".self_attention_res" : ".mlp_res");
          return [residualRead(stem + "_norm", stem + "_proj"), normalized, block];
        }
        const stem = path + ".hc_" + name;
        return [op("mHC 讀取與混合", { kind: "ew", shape: x, sub: `Sinkhorn × ${s.sinkhorn}`,
          w: [[stem + "_fn", [mix, s.hc * s.H]], [stem + "_base", [mix]], [stem + "_scale", [3]]] }),
        normalized, block, op("mHC 寫回 residual streams", { kind: "ew", shape: streams })];
      };
      return grp(type === "linear_attention" ? "KDA Decoder Layer" : s.dsa ? "Sparse MLA Decoder Layer" : "MLA Decoder Layer",
        { kind: "layer", shape: s.kimi ? x : streams, repeat: count, rvar: "i" }, [
          sublayer("attn", "input_layernorm", mixer), sublayer("ffn", "post_attention_layernorm", ffn),
        ]);
    };
    return root(op("input_ids", { kind: "io", shape: ["B", "T"] }), embedding(s, x, "model.embed_tokens.weight"),
      !s.kimi && op("展開 residual streams", { kind: "sh", shape: streams }),
      layerStack(keys, layer, { x: s.kimi ? x : streams }),
      s.kimi ? residualRead("model.output_attn_res_norm", "model.output_attn_res_proj")
        : op("平均合併 residual streams", { kind: "ew", shape: x }),
      normGrp(s, "Final RMSNorm", "model.norm", x), lmHead(s, x),
      op("logits", { kind: "io", shape: ["B", "T", s.V] }));
  },
  kv(s) {
    const linear = s.layerTypes.filter(type => type === "linear_attention").length;
    const index = s.layerTypes.filter((type, i) => type !== "linear_attention" && s.indexTypes?.[i] !== "shared").length;
    const { heads, dim, kernel } = s.delta;
    return makeKv([
      { name: "MLA", layers: s.L - linear, elems: s.mla.kvRank + s.mla.rotary, what: "壓縮 KV" },
      s.dsa && { name: "DSA indexer", layers: index, elems: s.dsa.width / (s.dsa.pool ?? 1), what: "索引 key" },
    ], [{ name: "KDA", layers: linear, bytes: 4 * heads * dim ** 2 + 6 * heads * dim * (kernel - 1),
      what: "FP32 delta state + BF16 Short Convolution" }]);
  },
};
