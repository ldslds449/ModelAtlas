/*
 * GLM-5.4（glm_loop，外層是 GlmLoopForConditionalGeneration）：GLM-5 的 Sparse MLA + MoE，加上「循環」。
 * Transformers 還沒有收錄；依 SGLang 的官方支援（srt/models/glm_loop.py、srt/configs/glm_loop.py）和 safetensors header：
 *   - 前段 P 層 → 循環核心 L 層跑 K 輪（同一組權重）→ 後段 C 層；實際執行 P + K·L + C 層
 *   - 每一輪開始時算 β = sigmoid(gate(RMSNorm(x)))，每個 token 一個值；這一輪的輸出 z 混回輸入：x ← x + β (z − x)
 *   - 第 2 輪起不跑 indexer，沿用第 1 輪同一層選出的 token；讀的是第 1 輪的 KV（選中的 token），加上自己這一輪最近 loop_swa_window 個 token 的 KV
 *   - gate 的權重在最外層：loop_region_gate_1_{輪}，不在 model. 底下
 */
import { grp, op, res, root } from "../lib/graph/ir.js";
import { embedding, gatedMlp, layerStack, lmHead, mlaGrp, moeGrp, normGrp } from "../lib/graph/blocks.js";
import { makeKv } from "../lib/kvcache.js";
import { k } from "../lib/keypointTopics.js";

const inLoop = (s, i) => i >= s.loop.core_start && i < s.loop.core_end;

export default {
  id: "glm-loop",
  name: "GLM Loop Transformer",
  modelTypes: ["glm_loop_text"],
  spec(c, cfg) {
    const L = c.num_hidden_layers, rp = c.rope_parameters || {}, P = c.loop_prelude_layers;
    return { H: c.hidden_size, L, I: c.intermediate_size, V: c.vocab_size, nh: c.num_attention_heads, nkv: c.num_key_value_heads, hd: c.qk_head_dim, maxPos: c.max_position_embeddings,
      norm: "rms", eps: c.rms_norm_eps, act: c.hidden_act, tie: c.tie_word_embeddings ?? cfg.tie_word_embeddings ?? false,
      ropeTheta: rp.rope_theta, mrope: rp.mrope_section ? { section: rp.mrope_section, interleaved: !!c.rope_interleave } : undefined,
      loop: { core_start: P, core_end: P + c.loop_layers, num_passes: c.loop_cycles, window: c.loop_swa_window },
      layerTypes: Array(L).fill("deepseek_sparse_attention"),
      indexTypes: c.indexer_types ?? Array(L).fill("full"),
      ffnTypes: (c.mlp_layer_types ?? Array.from({ length: L }, (_, i) => i < c.first_k_dense_replace ? "dense" : "sparse")).map(t => t === "dense" ? "dense" : "moe"),
      mla: { qRank: c.q_lora_rank, kvRank: c.kv_lora_rank, nope: c.qk_nope_head_dim, rotary: c.qk_rope_head_dim, value: c.v_head_dim },
      dsa: { heads: c.index_n_heads, width: c.index_head_dim, topk: c.index_topk },
      moe: { E: c.n_routed_experts, k: c.num_experts_per_tok, I: c.moe_intermediate_size, sharedI: c.moe_intermediate_size * c.n_shared_experts, sharedN: c.n_shared_experts,
        sharedName: ".shared_experts", sharedGate: false, router: c.scoring_func ?? "sigmoid", normTopk: c.norm_topk_prob ?? true, nGroup: c.n_group, topkGroup: c.topk_group,
        scale: c.routed_scaling_factor, auxCoef: null, correctionBias: true, correctionPath: ".gate.e_score_correction_bias" } };
  },
  build(s) {
    const x = ["B", "T", s.H], { core_start: a, core_end: b, num_passes: K, window } = s.loop;
    const layer = (key, start, count, index) => {
      const [ix, ffn] = key.split("|"), P = `model.layers.${index}`;
      return grp("Sparse MLA Decoder Layer", { kind: "layer", shape: x, repeat: count > 1 ? count : undefined, rvar: "i", sub: count === 1 ? `第 ${start + 1} 層` : undefined }, [
        res(normGrp(s, "RMSNorm", P + ".input_layernorm", x), mlaGrp(s, x, P + ".self_attn", { dsa: { ...s.dsa, reuse: ix === "shared" } })),
        res(normGrp(s, "RMSNorm", P + ".post_attention_layernorm", x), ffn === "dense" ? gatedMlp(s, x, P + ".mlp", s.I) : moeGrp(s, x, P + ".mlp")),
      ]);
    };
    const part = (from, to) => layerStack(s.indexTypes.slice(from, to).map((t, i) => `${t}|${s.ffnTypes[from + i]}`), layer, { x, offset: from });
    return root(
      op("input_ids", { kind: "io", shape: ["B", "T"] }),
      embedding(s, x, "model.embed_tokens.weight"),
      grp("前段", { kind: "layer", shape: x, badge: `${a} 層`, sub: `第 1～${a} 層，只跑一次` }, part(0, a)),
      grp("循環核心", { kind: "layer", shape: x, badge: `重用 ${K} 輪`, sub: `第 ${a + 1}～${b} 層，各輪用同一組權重` }, [
        op("β = sigmoid(gate(RMSNorm(x)))", { kind: "ew", shape: ["B", "T", 1], sub: "每輪開始時算，每個 token 一個值；RMSNorm 沒有權重，每輪有自己的 gate",
          w: Array.from({ length: K }, (_, i) => [[`loop_region_gate_1_${i}.weight`, [1, s.H]], [`loop_region_gate_1_${i}.bias`, [1]]]).flat() }),
        op("這一輪讀哪些 KV", { kind: "sh", shape: x, sub: `第 1 輪：indexer 選出的 token。第 2 輪起：沿用第 1 輪的選擇和 KV，再加上這一輪最近 ${window} 個 token` }),
        ...part(a, b),
        op("x + β (z − x)", { kind: "ew", shape: x, sub: "這一輪的輸出 z 依 β 混回這一輪的輸入 x，再進下一輪" }),
      ]),
      grp("後段", { kind: "layer", shape: x, badge: `${s.L - b} 層`, sub: `第 ${b + 1}～${s.L} 層，只跑一次` }, part(b, s.L)),
      normGrp(s, "Final RMSNorm", "model.norm", x),
      lmHead(s, x),
      op("logits", { kind: "io", shape: ["B", "T", s.V] }));
  },
  kv(s) {
    const latent = s.mla.kvRank + s.mla.rotary, extra = (s.loop.core_end - s.loop.core_start) * (s.loop.num_passes - 1);
    return makeKv([
      { name: "MLA（每層第 1 次執行）", layers: s.L, elems: latent, what: `壓縮 KV ${s.mla.kvRank} + 位置 key ${s.mla.rotary}` },
      { name: "MLA（循環第 2 輪起）", layers: extra, elems: latent, what: `只留最近 ${s.loop.window} 個 token`, window: s.loop.window },
      { name: "DSA indexer", layers: s.indexTypes.filter(t => t === "full").length, elems: s.dsa.width, what: "每個 token 的索引 key" },
    ], [], { full: 2 * s.L * s.nh * (s.hd + s.mla.value) });
  },
  keyPoints(s) {
    const n = s.loop.core_end - s.loop.core_start, run = s.L + n * (s.loop.num_passes - 1), full = s.indexTypes.filter(t => t === "full").length;
    return { infer: [
      k("arch", `Loop Transformer：checkpoint 有 ${s.L} 層，中間 ${n} 層用同一組權重跑 ${s.loop.num_passes} 輪，實際執行 ${run} 層。權重不變多，計算量變多。`),
      k("mem", `循環第 2 輪起只多留最近 ${s.loop.window} 個 token 的 KV，更早的內容讀第 1 輪的 KV，所以多跑一輪幾乎不增加長 context 的 KV cache。`),
      k("cost", `Sparse MLA：每個 query 最多看 ${s.dsa.topk} 個 token；${s.L} 層裡只有 ${full} 層自己選，其他層沿用前一次的選擇，第 2 輪也沿用第 1 輪的。`),
      k("cost", `MoE：每個 token 從 ${s.moe.E} 個 expert 選 ${s.moe.k} 個，加 1 個 shared expert；前 ${s.ffnTypes.filter(t => t === "dense").length} 層是 dense FFN。`),
      k("ctx", `最長 ${s.maxPos.toLocaleString()} 個 token，RoPE θ = ${s.ropeTheta}。`),
    ], train: [
      k("stable", "每輪結束時，每個 token 用一個 0 到 1 的 β 決定要接受多少新結果；β 接近 0 時這個 token 幾乎保持原樣。"),
      k("obj", "Router 用 sigmoid，偏差只影響選哪些 expert，不影響 expert 的權重。"),
    ] };
  },
  dims: s => [["hidden", s.H], ["層數", s.L], ["實際執行", `${s.L + (s.loop.core_end - s.loop.core_start) * (s.loop.num_passes - 1)} 層`], ["heads", s.nh], ["KV latent", s.mla.kvRank], ["experts", `${s.moe.E} 選 ${s.moe.k}`], ["vocab", s.V]],
  sections: s => [
    ["循環", [["前段", `第 1～${s.loop.core_start} 層`], ["循環核心", `第 ${s.loop.core_start + 1}～${s.loop.core_end} 層，共 ${s.loop.num_passes} 輪`], ["後段", `第 ${s.loop.core_end + 1}～${s.L} 層`], ["第 2 輪起的 KV window", s.loop.window]]],
    ["Attention", [["KV latent", s.mla.kvRank], ["Q latent", s.mla.qRank], ["每個 head 的 Q、K", `${s.mla.nope} + ${s.mla.rotary}（RoPE）`], ["每個 head 的 V", s.mla.value], ["indexer", `${s.dsa.heads} heads × ${s.dsa.width}，選 ${s.dsa.topk} 個 token`]]],
    ["FFN", [["MoE", `${s.moe.E} 選 ${s.moe.k}，加 ${s.moe.sharedN} 個 shared`], ["Expert 寬度", s.moe.I], ["Dense FFN 寬度", s.I]]],
  ],
};
