/*
 * Ling 3.x（bailing_hybrid；多模態版外層是 bailing_moe_v3_vl）：
 *   - 每 layer_group_size 層的最後 1 層是 MLA（有 RoPE），其他層是 Kimi Delta Attention；最後不滿一組的層也是 MLA
 *   - Ling 3.3 的 MLA 層改成 CSA：壓縮索引（每 index_compress_ratio 個 token 併成 1 個 key）先選 token，再直接在壓縮過的 KV 上算 attention
 *     （w_kc 把 query 投影到 KV latent、w_vc 把結果投影回 head，取代 kv_b_proj；數學上和 MLA 相同）。layer_group_size 是每層一個值的陣列，0 = CSA
 *   - MLA 的輸出 gate 每個 head 一個值；KDA 的 decay 和 gate 都是完整的 Linear（no_kda_lora）
 *   - MoE：sigmoid + 分組路由，偏差（gate.expert_bias）只用於選擇 expert；最後幾層的 SwiGLU 有上限（expert_swiglu_limit_list）
 *   - LLaDA3.0-Live 的 Thinker（llada3_live_text）是同一個架構的小模型，外加聲音編碼器，並且能自己打草稿：
 *     KDA 多一組往右看的卷積和反向掃描，一次猜一個區塊，再用原本的 causal 路徑驗證。Talker（語音合成）是另一個模型，不畫
 *   - LLaDA3.0-Air（llada3_moe）：同樣能自己打草稿，沒有聲音。模型最後多兩個小 head，都讀 final norm 之後的 hidden：
 *     p_head（SOLDIFF 的 Order Prior，決定區塊裡先填哪個位置）和 correction_head（草稿修正，用前一個草稿 token 替下一個位置的候選重新打分）。
 *     Transformers 的程式沒有這兩個 head，照 model card 指定的 SGLang 分支（asahi/llada3_moe）畫
 *   - 權重名稱：attention 不是 self_attn，embedding 是 word_embeddings，MLA 的輸出投影叫 dense
 */
import { grp, op, par, renamePaths, res, root } from "../lib/graph/ir.js";
import { embedding, gatedMlp, layerStack, lin, lmHead, mlaGrp, moeGrp, normGrp, ropeGrp } from "../lib/graph/blocks.js";
import { makeKv } from "../lib/kvcache.js";
import { k } from "../lib/keypointTopics.js";
import { delta } from "./kdaHybrid.js";
import { qwenAudio } from "./audio.js";

/* [0,0,…,10,10] → { from: 起始層, values: [10] }；全部是 0 時是 null */
const limits = list => {
  const from = (list ?? []).findIndex(Boolean);
  return from < 0 ? null : { from, values: [...new Set(list.slice(from).filter(Boolean))] };
};
const limitText = l => l && `第 ${l.from + 1} 層起 ±${l.values.join(" / ")}`;

/* 壓縮索引：每 ratio 個 token 用學得的權重併成 1 個 key，選出分數最高的 topk / ratio 組 */
function compressedIndexer(s, x, path) {
  const { heads, dim, ratio, topk, pooled } = s.indexer, [B, T, H] = x, keys = [B, `T/${ratio}`, dim], qr = [B, T, s.mla.qRank];
  return grp("Compressed Sparse Indexer", { kind: "attn", shape: [B, T, `min(T,${topk})`], sub: `${heads} heads × ${dim} 維 · 每 ${ratio} 個 token 併成 1 個 key` }, [
    par([
      { label: "Q", c: [lin("wq_b", path + ".wq_b", s.mla.qRank, heads * dim, qr, false), ropeGrp(s, [B, heads, T, s.mla.rotary])] },
      { label: "K", c: [lin("wk", path + ".wk", H, dim, x, false),
        pooled && op("wk_gate", { kind: "mm", shape: [B, T, dim], sub: `Linear ${H} → ${dim}：每個 token 每一維的權重`, w: [[path + ".wk_gate.weight", [dim, H]]] }),
        op(`每 ${ratio} 個 token 加權平均成 1 個 key`, { kind: "ew", shape: keys, sub: pooled ? "組內 softmax(gate + 組內位置 bias)，逐維加權" : "組內平均", w: pooled ? [[path + ".wk_gate_ape", [ratio, dim]]] : undefined }),
        normGrp({ norm: s.indexer.norm, eps: s.indexer.eps }, s.indexer.norm === "layer" ? "Key LayerNorm" : "Key RMSNorm", path + ".k_norm", keys),
        ropeGrp(s, [B, `T/${ratio}`, s.mla.rotary])] },
      { label: "權重", c: [lin("weights_proj", path + ".weights_proj", H, heads, x, false)] },
    ]),
    op("Σ_h w_h · ReLU(q_h · k̄)", { kind: "mm", shape: [B, T, `T/${ratio}`], sub: "每個 query 對每一組打分" }),
    op(`選 top-${topk / ratio} 組 → 展開成 ${topk} 個 token`, { kind: "sh", shape: [B, T, `min(T,${topk})`], sub: `還沒湊滿 ${ratio} 個的最後一組直接加選` }),
  ]);
}

function csa(s, x, path) {
  const [B, T, H] = x, { nh } = s, { qRank, kvRank, nope, rotary, value } = s.mla, qr = [B, T, qRank], lat = [B, T, kvRank];
  const scores = [B, nh, T, `min(T,${s.indexer.topk})`], out = [B, nh, T, value], perHead = s.gate === "head_wise";
  return grp("Multi-head Latent Attention", { kind: "attn", shape: x, sub: `CSA · 直接在 KV latent ${kvRank} 上算 · 選 ${s.indexer.topk} 個 token` }, [
    par([
      { label: "Q", c: [
        lin("q_a_proj", path + ".q_a_proj", H, qRank, x, false), normGrp(s, "Q latent RMSNorm", path + ".q_a_layernorm", qr),
        lin("q_b_proj", path + ".q_b_proj", qRank, nh * (nope + rotary), qr, false),
        op("w_kc：query → KV latent", { kind: "mm", shape: [B, nh, T, kvRank], sub: `每個 head ${nope} → ${kvRank}，不用把 K 解壓縮`, w: [[path + ".w_kc", [nh, nope, kvRank]]] }),
        ropeGrp(s, [B, nh, T, rotary]), op("Concat Q", { kind: "sh", shape: [B, nh, T, kvRank + rotary] }),
      ] },
      { label: "KV", c: [
        lin("kv_a_proj_with_mqa", path + ".kv_a_proj_with_mqa", H, kvRank + rotary, x, false),
        op("Split KV latent and shared key", { kind: "sh", shape: lat }), normGrp(s, "KV latent RMSNorm", path + ".kv_a_layernorm", lat),
        ropeGrp(s, [B, 1, T, rotary]), op("KV cache", { kind: "sh", shape: [B, T, kvRank + rotary], sub: "壓縮 KV 與共用位置 key" }),
      ] },
    ]),
    compressedIndexer(s, x, path + ".indexer"),
    op("Q · Kᵀ", { kind: "mm", shape: scores }),
    op(`÷ √${nope + rotary} + causal mask`, { kind: "ew", shape: scores, sub: "只看索引選出的 token" }),
    op("softmax", { kind: "sm", shape: scores }),
    op("· KV latent", { kind: "mm", shape: [B, nh, T, kvRank] }),
    op("w_vc：latent → V", { kind: "mm", shape: out, sub: `每個 head ${kvRank} → ${value}`, w: [[path + ".w_vc", [nh, kvRank, value]]] }),
    s.gate && op("× sigmoid(g_proj)", { kind: "ew", shape: out, sub: perHead ? "每個 head 一個值" : undefined, w: [[path + ".g_proj.weight", [perHead ? nh : nh * value, H]]] }),
    op("合併 attention heads", { kind: "sh", shape: [B, T, nh * value] }),
    lin("dense", path + ".dense", nh * value, H, [B, T, nh * value], false),
  ]);
}

/* SOLDIFF 的 Order Prior：一次猜一整塊時，替每個位置打一個分數，分數高的先填 */
function orderPrior(s, x) {
  const [B, T, H] = x, I = s.prior.I, z = [B, T, I];
  return grp("Order Prior", { kind: "mlp", shape: [B, T], sub: `${H} → ${I} → 1 · 每個位置一個分數` }, [
    normGrp({ norm: "rms", eps: s.prior.eps }, "RMSNorm", "p_head.norm", x),
    lin("gate_up", "p_head.gate_up", H, 2 * I, x, false),
    op("SwiGLU", { kind: "ew", shape: z, sub: "分成 gate 和 up：SiLU(gate) × up" }),
    lin("score", "p_head.score", I, 1, z, false),
    op("分數高的位置先填", { kind: "io", shape: [B, T], sub: "只在區塊擴散時用" }),
  ]);
}

/* 草稿修正：草稿的每個位置只留前 20 個候選，GRU 照順序讀前面抽到的 token，替候選重新打分（Self-Spec 取樣時才用） */
function correctionHead(s, x) {
  const [B, , H] = x, P = "correction_head", { gru: G, key: K, pool, strength: M } = s.correction, state = [B, "D", G], q = [B, "D", K], c = [B, "D", pool];
  return grp("Correction Head", { kind: "attn", shape: c, sub: `GRU ${G} · 每個位置 ${pool} 個候選 · FP32 · D = 草稿長度` }, [
    par([
      { label: "前面的草稿", c: [
        op("接起：前一個 token、正規化 hidden × embedding 長度", { kind: "sh", shape: [B, "D", 2 * H], sub: "前一個 token 的 embedding（和主模型共用），和前一個位置的 hidden" }),
        op("GRU", { kind: "mm", shape: state, sub: "一個 token 一個 token 往後讀，記住前面抽到什麼", w: [[P + ".gru.weight_ih_l0", [3 * G, 2 * H]], [P + ".gru.weight_hh_l0", [3 * G, G]]] }),
        lin("proj", P + ".proj", G, K, state, false),
      ] },
      { label: "這個位置", c: [lin("gate", P + ".gate", H, K, [B, "D", H], true), op("2 · sigmoid", { kind: "sm", shape: q })] },
      { label: "候選", c: [op(`取前 ${pool} 個候選的 embedding`, { kind: "sh", shape: [B, "D", pool, H], sub: "和主模型共用 embedding，再做 RMS 正規化（沒有權重）" }), lin("key", P + ".key", H, K, [B, "D", pool, H], false)] },
      { label: "修正強度", c: [
        op("位置、第一二名差距、前一個 token 的機率和名次", { kind: "sh", shape: [B, "D", 4] }),
        lin("strength.0", P + ".strength.0", 4, M, [B, "D", 4], true), op("SiLU", { kind: "ew", shape: [B, "D", M] }),
        par([
          { label: "η", c: [lin("strength.2", P + ".strength.2", M, 1, [B, "D", M], true), op("2 · sigmoid", { kind: "sm", shape: [B, "D", 1] })] },
          { label: "α", c: [op("exp(scale_weight · 特徵 + preview · hidden)", { kind: "mm", shape: [B, "D", 1], sub: "限制在 0.25～8", w: [[P + ".scale_weight", [M]], [P + ".preview", [1, H]]] })] },
        ]),
      ] },
    ]),
    op("候選 · (proj × gate)", { kind: "mm", shape: c, sub: "每個候選一個修正量" }),
    op("log p + η × 修正量", { kind: "ew", shape: c, sub: "p 是主模型打草稿時的機率" }),
    op("× α / temperature → softmax", { kind: "sm", shape: c, sub: "抽出這個位置的草稿 token，再處理下一個位置" }),
  ]);
}

export default {
  id: "ling",
  name: "Ling（KDA + MLA）",
  modelTypes: ["bailing_hybrid", "llada3_live_text", "llada3_moe"],
  spec(c, cfg) {
    const L = c.num_hidden_layers, group = c.layer_group_size, I = c.moe_intermediate_size, heads = c.num_attention_heads;
    const csaOn = (c.index_compress_ratio ?? 1) > 1;
    const lora = c.no_kda_lora === false || !!c.use_kda_lora;
    const live = c.model_type === "llada3_live_text", air = c.model_type === "llada3_moe", right = live || air;
    const prior = air && cfg.soldiff_config?.prior;
    return { H: c.hidden_size, L, I: c.intermediate_size, V: c.vocab_size, nh: heads, nkv: c.num_key_value_heads, hd: c.head_dim, maxPos: c.max_position_embeddings,
      norm: "rms", eps: c.rms_norm_eps, tie: c.tie_word_embeddings ?? cfg.tie_word_embeddings ?? false, act: c.hidden_act ?? "silu",
      ropeTheta: c.rope_theta, mrope: c.mrope_section ? { section: c.mrope_section } : undefined,
      layerTypes: Array.isArray(group) ? group.slice(0, L).map(g => g ? "linear_attention" : csaOn ? "csa_attention" : "mla_attention")
        : Array.from({ length: L }, (_, i) => (i + 1) % group === 0 || i >= Math.floor(L / group) * group ? "mla_attention" : "linear_attention"),
      ffnTypes: Array.from({ length: L }, (_, i) => i < c.first_k_dense_replace ? "dense" : "moe"),
      mla: { qRank: c.q_lora_rank, kvRank: c.kv_lora_rank, nope: c.qk_nope_head_dim, rotary: c.use_mla_nope ? 0 : c.qk_rope_head_dim, value: c.v_head_dim },
      indexer: csaOn ? { heads: c.index_n_heads, dim: c.index_head_dim, ratio: c.index_compress_ratio, topk: c.index_topk, pooled: !!c.index_weighted_pooling,
        norm: c.index_k_norm_type === "LayerNorm" ? "layer" : "rms", eps: c.index_k_norm_eps ?? c.rms_norm_eps } : null,
      gate: c.gated_attention_proj_granularity_type ?? null,
      delta: { heads, dim: c.head_dim, kernel: c.short_conv_kernel_size, fullGate: !lora, fullDecay: !lora, perHeadDecay: true, lower: c.kda_lower_bound, right: right ? c.short_conv_kernel_size - 1 : 0 },
      ...(live && { lmPrefix: "thinker.language_model.model.", lmHead: "thinker.language_model.lm_head.weight", audio: cfg.audio_config, selfSpec: c.self_spec_config?.block_size }),
      ...(air && { selfSpec: c.llada3_config?.block_size, prior: prior ? { I: prior.intermediate_size, eps: prior.rms_norm_eps } : null,
        correction: cfg.correction_head_config ? { gru: 512, key: 1024, pool: 20, strength: 32 } : null }),   // 寬度寫死在 SGLang 的 CorrectionHead，config 沒有
      limit: limits(c.expert_swiglu_limit_list), sharedLimit: limits(c.share_expert_swiglu_limit_list),
      moe: { E: c.num_experts, k: c.num_experts_per_tok, I, sharedI: c.moe_shared_expert_intermediate_size ?? I * (c.num_shared_experts ?? 1), sharedN: c.num_shared_experts ?? 1,
        sharedName: ".shared_experts", sharedGate: false, router: c.score_function ?? "sigmoid", normTopk: c.norm_topk_prob ?? true,
        nGroup: c.n_group, topkGroup: c.topk_group, scale: c.routed_scaling_factor, auxCoef: null,
        correctionBias: c.moe_router_enable_expert_bias ?? true, correctionPath: ".gate.expert_bias" } };
  },
  audio(s) {
    const c = s.audio, q = "thinker.multi_modal_projector.projector";
    return qwenAudio(c, { p: "thinker.audio_encoder", conv: "conv", post: "layer_norm", position: `固定的 sinusoidal，每一塊從 0 重新算（每塊 ${c.max_position_embeddings} 個位置），沒有權重`,
      projector: [[q + ".0", c.d_model, c.adapter_hidden_dim], [q + ".2", c.adapter_hidden_dim, c.adapter_output_dim]] });
  },
  build(s) {
    const x = ["B", "T", s.H];
    const layer = (key, start, count, index) => {
      const [type, ffn] = key.split("|"), P = `model.layers.${index}`, linear = type === "linear_attention", A = P + ".attention";
      const sparse = type === "csa_attention";
      const mixer = linear ? delta(s, x, A) : sparse ? csa(s, x, A) : mlaGrp(s, x, A, { outputGate: !!s.gate, gatePerHead: s.gate === "head_wise", gateSub: s.gate === "head_wise" ? "每個 head 一個值" : undefined });
      if (!linear && !sparse) renamePaths(mixer, p => p.replace(/\.o_proj\./, ".dense."));
      return grp(linear ? "KDA Decoder Layer" : sparse ? "CSA Decoder Layer" : "MLA Decoder Layer", { kind: "layer", shape: x, repeat: count, rvar: "i", sub: count === 1 ? `第 ${start + 1} 層` : undefined }, [
        res(normGrp(s, "RMSNorm", P + ".input_layernorm", x), mixer),
        res(normGrp(s, "RMSNorm", P + ".post_attention_layernorm", x), ffn === "dense" ? gatedMlp(s, x, P + ".mlp", s.I) : moeGrp(s, x, P + ".mlp")),
      ]);
    };
    return root(op("input_ids", { kind: "io", shape: ["B", "T"] }), embedding(s, x, "model.word_embeddings.weight"),
      layerStack(s.layerTypes.map((t, i) => `${t}|${s.ffnTypes[i]}`), layer, { x }),
      normGrp(s, "Final RMSNorm", "model.norm", x),
      s.prior || s.correction ? par([
        { label: "主模型", c: [lmHead(s, x), op("logits", { kind: "io", shape: ["B", "T", s.V] })] },
        s.prior && { label: "填字順序（區塊擴散）", c: [orderPrior(s, x)] },
        s.correction && { label: "修正草稿（Self-Spec 取樣）", c: [correctionHead(s, x)] },
      ].filter(Boolean)) : [lmHead(s, x), op("logits", { kind: "io", shape: ["B", "T", s.V] })]);
  },
  kv(s) {
    const linear = s.layerTypes.filter(t => t === "linear_attention").length, { heads, dim, kernel } = s.delta;
    return makeKv([{ name: "MLA", layers: s.L - linear, elems: s.mla.kvRank + s.mla.rotary, what: `壓縮 KV ${s.mla.kvRank} + 位置 key ${s.mla.rotary}` },
      ...(s.indexer ? [{ name: "壓縮索引 key", layers: s.L - linear, elems: s.indexer.dim / s.indexer.ratio, what: `每 ${s.indexer.ratio} 個 token 一個 ${s.indexer.dim} 維 key` }] : [])],
      [{ name: "KDA", layers: linear, bytes: 4 * heads * dim ** 2 + 6 * heads * dim * (kernel - 1), what: "FP32 delta state + BF16 Short Convolution" }]);
  },
  keyPoints(s) {
    const linear = s.layerTypes.filter(t => t === "linear_attention").length, m = s.moe;
    return { infer: [
      k("mem", `${s.L} 層裡有 ${linear} 層 Kimi Delta Attention，狀態大小固定；只有 ${s.L - linear} 層 MLA 的 KV cache 會隨 context 變長。`),
      k("cost", `MoE：先從 ${m.nGroup} 組 expert 選 ${m.topkGroup} 組，再從裡面選 ${m.k} 個（共 ${m.E} 個），加 1 個 shared expert。`),
      s.indexer && k("cost", `CSA：${s.L - linear} 層 MLA 先用壓縮索引（每 ${s.indexer.ratio} 個 token 一個 key）選出 ${s.indexer.topk} 個 token，再直接在 ${s.mla.kvRank} 維的 KV latent 上算 attention，不用先解壓縮。`),
      k("arch", "MLA 的輸出 gate 每個 head 只有一個值，可以整個 head 一起關掉。"),
      s.selfSpec && k("cost", `自己打草稿：同一份權重先一次猜一個區塊（config 的區塊長度是 ${s.selfSpec} 個 token；KDA 多看區塊裡後面的 token），再用原本的 causal 路徑驗證，不用另外的草稿模型。`),
      s.correction && k("cost", `草稿是整塊一起猜的，彼此沒對過。Correction Head 用一個小 GRU 讀前面抽到的 token，替下一個位置的 ${s.correction.pool} 個候選重新打分，不用再跑一次主模型；貪婪解碼時不用。`),
      s.prior && k("arch", "Order Prior 替區塊裡每個位置打分數，決定區塊擴散時先填哪裡。"),
      s.audio && k("use", "圖上只畫負責聽和想的 Thinker；把文字唸出來的 Talker 是同一個 repo 裡的另一個模型，沒有畫。"),
    ].filter(Boolean), train: [
      k("stable", "Router 用 sigmoid，偏差只影響選哪些 expert，不影響 expert 的權重。"),
      (s.limit || s.sharedLimit) && k("stable", `最後幾層的 SwiGLU 限制 gate 和 up 的大小（${[s.limit && `expert ${limitText(s.limit)}`, s.sharedLimit && `shared ${limitText(s.sharedLimit)}`].filter(Boolean).join("；")}），避免少數 expert 輸出太大的數值。`),
      s.delta.lower != null && k("stable", `KDA 的 decay（log）不低於 ${s.delta.lower}，記憶不會一次全部忘掉。`),
    ].filter(Boolean) };
  },
};
