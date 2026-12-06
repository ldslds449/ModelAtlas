/*
 * 通用 decoder-only 模板（Llama 家族）：Embedding → [Norm → Attention → Norm → MLP/MoE] × L → Norm → LM Head
 * 大部分新的 decoder 模型只要在 VARIANTS 加一行就好；結構真的不同時才新增一個架構檔。
 */
import { root, res, op, grp } from "../lib/graph/ir.js";
import { k } from "../lib/keypointTopics.js";
import { attnGrp, gatedMlp, moeGrp, normGrp, embedding, lmHead, layerStack } from "../lib/graph/blocks.js";
import { fmtBytes, fmtP } from "../lib/format.js";
import { makeKv, kvAt } from "../lib/kvcache.js";

/*
 * model_type → 和 Llama 不同的地方（都可以被 config 裡的欄位覆蓋）
 *   qkvBias    q/k/v_proj 有 bias           qkNorm     Q、K 在 RoPE 前做 RMSNorm
 *   gemma      RMSNorm 是 × (1 + w)，embedding × √H     sandwich   attention / FFN 前後都有 norm
 *   fused      qkv_proj、gate_up_proj 合併（Phi-3）      norm       "layer" = LayerNorm
 *   moeNames   "mixtral"：expert 權重叫 w1/w2/w3，放在 block_sparse_moe 下
 *   sharedGate shared expert 有 sigmoid gate（Qwen2-MoE）
 *   slidingPattern  每 N 層有 1 層全域 attention（Gemma 3），其他層 sliding window
 */
export const VARIANTS = {
  llama: {}, mistral: {}, ministral: {}, yi: {}, deepseek: {}, granite: {}, internlm2: {}, cohere: {}, exaone: {}, smollm3: {}, olmo: {}, olmo2: { qkNorm: true },
  mixtral: { moeNames: "mixtral" },
  qwen2: { qkvBias: true }, qwen2_moe: { qkvBias: true, sharedGate: true },
  qwen3: { qkNorm: true }, qwen3_moe: { qkNorm: true },
  gemma: { gemma: true }, gemma2: { gemma: true, sandwich: true, slidingPattern: 2 }, gemma3: { gemma: true, sandwich: true, qkNorm: true, slidingPattern: 6 },
  phi3: { fused: true }, starcoder2: { norm: "layer" }, stablelm: { norm: "layer" },
};

/* 每一層的 key：attention 種類，有 dense / MoE 混合時再加上「|dense」「|moe」 */
const stackTypes = s => s.ffnTypes ? s.ffnTypes.map((f, i) => `${s.layerTypes?.[i] || ""}|${f}`) : s.layerTypes;

export default {
  id: "decoder",
  name: "Decoder-only（Llama 家族）",
  match: () => true, // 放在註冊表最後：其他架構都不符合時用這個
  spec(c, cfg, { mt, warnings }) {
    const H = c.hidden_size, L = c.num_hidden_layers, nh = c.num_attention_heads;
    if (!H || !L || !nh) throw new Error(`無法從 config 讀出 hidden_size / num_hidden_layers / num_attention_heads（model_type = ${mt || "未知"}）。`);
    const V = VARIANTS[mt];
    if (!V) warnings.push(`model_type「${mt}」沒有專屬模板，先用通用 decoder 模板畫，細節可能不準。請對照「權重 Tensors」分頁的實際權重。`);
    const v = V || {};
    if (c.kv_lora_rank || c.q_lora_rank) warnings.push("這個模型用 MLA（Multi-head Latent Attention），通用模板會把它畫成一般 attention。");
    const experts = c.num_local_experts ?? c.num_experts ?? c.n_routed_experts ?? 0;
    const rp = c.rope_scaling || c.rope_parameters || {};
    const s = {
      H, L, nh, nkv: c.num_key_value_heads ?? nh, hd: c.head_dim ?? (H / nh), I: c.intermediate_size, V: c.vocab_size, maxPos: c.max_position_embeddings,
      act: c.hidden_act || c.hidden_activation || "silu", norm: v.norm || "rms",
      eps: c.rms_norm_eps ?? c.layer_norm_eps ?? c.norm_eps ?? 1e-6,
      ropeTheta: c.rope_theta ?? c.rope_parameters?.rope_theta ?? 10000, ropeType: c.rope_scaling?.rope_type || c.rope_scaling?.type || null,
      qkvBias: c.attention_bias ?? !!v.qkvBias, oBias: c.attention_bias ?? false, mlpBias: c.mlp_bias ?? false,
      // MLA（DeepSeek-V2/V3 等）：KV 先壓成低秩的 latent；通用模板還是畫成一般 attention，這裡只記下維度給術語說明用
      mla: c.kv_lora_rank ? { kvRank: c.kv_lora_rank, qRank: c.q_lora_rank ?? null, rope: c.qk_rope_head_dim ?? 64, nope: c.qk_nope_head_dim ?? 128, v: c.v_head_dim ?? 128 } : null,
      qkNorm: !!v.qkNorm, tie: c.tie_word_embeddings ?? cfg.tie_word_embeddings ?? true,
      sliding: (c.sliding_window && c.use_sliding_window !== false) ? c.sliding_window : null,
      gemma: !!v.gemma, sandwich: !!v.sandwich,
      attnScale: c.query_pre_attn_scalar ?? null, attnSoftcap: c.attn_logit_softcapping ?? null, finalSoftcap: c.final_logit_softcapping ?? null,
      fused: !!v.fused,
      moe: experts ? { E: experts, k: c.num_experts_per_tok ?? 2, I: c.moe_intermediate_size ?? c.intermediate_size,
        sharedI: c.shared_expert_intermediate_size ?? (c.n_shared_experts ? c.n_shared_experts * (c.moe_intermediate_size ?? c.intermediate_size) : 0),
        sharedN: c.n_shared_experts ?? (c.shared_expert_intermediate_size ? 1 : 0),
        sharedGate: !!v.sharedGate, mixtral: v.moeNames === "mixtral",
        // router：softmax / sigmoid、選完 top-k 後要不要重新正規化、分組路由（DeepSeek-V3）、訓練時的負載平衡 loss
        router: c.scoring_func || "softmax", normTopk: c.norm_topk_prob ?? (v.moeNames === "mixtral" ? true : null),
        nGroup: c.n_group ?? null, topkGroup: c.topk_group ?? null, scale: c.routed_scaling_factor ?? null,
        auxCoef: c.router_aux_loss_coef ?? c.aux_loss_alpha ?? null } : null,
    };
    if (!s.I && !s.moe) throw new Error("config 裡沒有 intermediate_size。");
    if (rp.mrope_section) s.mrope = { section: rp.mrope_section, interleaved: !!rp.mrope_interleaved };
    // 哪些層是 MoE、哪些是 dense FFN（mlp_only_layers / decoder_sparse_step / first_k_dense_replace）
    if (s.moe) {
      const only = new Set(c.mlp_only_layers || []), step = c.decoder_sparse_step ?? 1, first = c.first_k_dense_replace ?? 0, freq = c.moe_layer_freq ?? 1;
      const f = Array.from({ length: L }, (_, i) => only.has(i) || i < first || (i + 1) % step || (i - first) % freq ? "dense" : "moe");
      if (f.includes("dense")) { s.ffnTypes = f; if (!s.I) throw new Error("有 dense FFN 層，但 config 沒有 intermediate_size。"); }
    }
    if (v.slidingPattern) s.slidingPattern = c.sliding_window_pattern ?? v.slidingPattern;
    // 每一層的種類：有 layer_types 就用，否則依 sliding window 的規則產生
    s.layerTypes = c.layer_types || (s.slidingPattern ? Array.from({ length: L }, (_, i) => (i + 1) % s.slidingPattern ? "sliding_attention" : "full_attention") : null);
    return s;
  },
  build(s) {
    const B = "B", T = "T", x = [B, T, s.H];
    const nn = s.norm === "rms" ? "RMSNorm" : "LayerNorm";
    const layer = (key, start, count, idx) => {
      const [type, ffnType] = s.ffnTypes ? key.split("|") : [key, null];
      const dense = ffnType === "dense";
      const L = `model.layers.${idx}`;
      const local = type === "sliding_attention";
      const ss = type && !local ? { ...s, sliding: null } : s;   // 全域層：不畫 sliding window
      const attn = attnGrp(ss, x, { P: L + ".self_attn", names: s.fused ? { q: "q", k: "k", v: "v", o: "o_proj" } : { q: "q_proj", k: "k_proj", v: "v_proj", o: "o_proj" },
        rope: true, causal: true, bias: { qkv: s.qkvBias, o: s.oBias }, fused: s.fused ? "qkv_proj" : null });
      const ffn = s.moe && !dense ? moeGrp(s, x, L + ".mlp") : gatedMlp(s, x, L + ".mlp", s.I);
      const title = (type ? (local ? "Decoder Layer（local）" : "Decoder Layer（global）") : "Decoder Layer") + (dense ? "（dense FFN）" : "");
      return grp(title, { kind: "layer", shape: x, repeat: count > 1 ? count : undefined, rvar: "i",
        sub: [count === 1 ? `第 ${start + 1} 層` : "", type ? (local ? `sliding window ${s.sliding}` : "看全部 token") : s.sliding ? `sliding window ${s.sliding}` : ""].filter(Boolean).join(" · ") }, [
        res(normGrp(s, nn, L + ".input_layernorm", x), attn, s.sandwich && normGrp(s, "RMSNorm (post-attn)", L + ".post_attention_layernorm", x)),
        res(normGrp(s, nn, L + (s.sandwich ? ".pre_feedforward_layernorm" : ".post_attention_layernorm"), x), ffn,
          s.sandwich && normGrp(s, "RMSNorm (post-ffn)", L + ".post_feedforward_layernorm", x))]);
    };
    return root(
      op("input_ids", { kind: "io", shape: [B, T] }),
      embedding(s, x, "model.embed_tokens.weight"),
      s.gemma && op(`× √${s.H}`, { kind: "ew", shape: x, sub: "embedding 縮放" }),
      stackTypes(s) ? layerStack(stackTypes(s), layer, { x }) : layer(null, 0, s.L, "{i}"),
      normGrp(s, "Final " + nn, "model.norm", x),
      lmHead(s, x),
      s.finalSoftcap && op("logit soft-cap", { kind: "ew", shape: [B, T, s.V], sub: `${s.finalSoftcap} · tanh(x / ${s.finalSoftcap})` }),
      op("logits", { kind: "io", shape: [B, T, s.V] }));
  },
  /** KV cache 明細（見 lib/kvcache.js）：full attention 層存完整 context，sliding window 層最多存 window 個 token */
  kv(s) {
    const types = s.layerTypes || Array(s.L).fill(s.sliding ? "sliding_attention" : "full_attention");
    const nS = s.sliding ? types.filter(t => t === "sliding_attention").length : 0;
    const nLin = types.filter(t => t === "linear_attention").length;
    const e = 2 * s.nkv * s.hd, what = `2（K 和 V）× ${s.nkv} 個 KV head × head_dim ${s.hd}`;
    return makeKv([
      { name: nS ? "Full attention 層" : "Attention 層", layers: s.L - nS - nLin, elems: e, what },
      { name: "Sliding window 層", layers: nS, elems: e, what, window: s.sliding },
    ], [], {
      mha: 2 * s.L * s.nh * s.hd * 2,
      notes: nLin ? [`有 ${nLin} 層 linear attention，通用模板不知道它們的狀態大小，沒有算進去。`] : [],
    });
  },
  keyPoints(s, { kv, moe }) {
    const I = [], T = [], kb = fmtBytes;
    const kind = s.nkv === s.nh ? "MHA" : s.nkv === 1 ? "MQA" : `GQA（${s.nh / s.nkv} 個 Q head 共用 1 組 KV）`;
    // 推論
    const sw = kv.cache.find(g => g.window);
    I.push(k("mem", `${kind}：KV cache 32K context ≈ ${kb(kvAt(kv, 32768))}${s.nkv < s.nh ? `，是 MHA 的 ${s.nkv}/${s.nh}` : ""}。`
      + (sw ? ` ${sw.layers === s.L ? "每一層都" : `${s.L} 層裡有 ${sw.layers} 層`}是 sliding window ${s.sliding}，這些層的 KV cache 最多只存 ${s.sliding} 個 token${kvAt(kv, 32768) < kv.perTok * 32768 ? `（不然會是 ${kb(kv.perTok * 32768)}）` : ""}。` : "")));
    if (s.moe) I.push(k("cost", `MoE：每個 token 只算 ${s.moe.k} / ${s.moe.E} 個 expert${s.moe.sharedI ? " + shared expert" : ""}，啟用 ${fmtP(moe.active)}（總參數的 ${(moe.active / moe.total * 100).toFixed(0)}%）；batch 大時不同 token 會用到不同 expert，頻寬需求接近 dense。`));
    I.push(k("ctx", s.mrope ? `位置編碼是 M-RoPE：head 維度分給時間 / 高 / 寬 ${s.mrope.section.join("/")}，θ = ${s.ropeTheta}，最長 ${s.maxPos}。`
      : `RoPE θ = ${s.ropeTheta}${s.ropeType ? `，用 ${s.ropeType} 延長 context` : ""}，最長 ${s.maxPos}。`));
    if (s.finalSoftcap) I.push(k("arch", `輸出 logit 經過 tanh soft-cap（${s.finalSoftcap}），取樣前的分數不會超過 ±${s.finalSoftcap}。`));
    // 訓練
    if (s.qkNorm) T.push(k("stable", "Q、K 在 RoPE 前各做一次 RMSNorm（QK-Norm），避免 attention logit 變得太大，訓練比較穩定。"));
    if (s.sandwich) T.push(k("stable", "每個 sub-block 前後都有 RMSNorm（sandwich norm），控制 residual 的數值大小。"));
    if (s.attnSoftcap) T.push(k("stable", `attention logit 用 tanh soft-cap（${s.attnSoftcap}）限制，防止訓練時 logit 爆大。`));
    if (s.gemma) T.push(k("stable", `RMSNorm 寫成 × (1 + w)，w 從 0 開始；embedding 乘上 √${s.H}，讓輸入和 hidden state 的大小相近。`));
    if (s.moe) T.push(k("obj", `MoE 的 router 要學會分配 token：${s.moe.auxCoef != null ? `負載平衡 loss 係數 ${s.moe.auxCoef}，` : "通常加負載平衡 loss，"}避免少數 expert 被用爆、其他 expert 學不到東西。${s.ffnTypes ? ` 其中 ${s.ffnTypes.filter(f => f === "dense").length} 層是 dense FFN。` : ""}`));
    T.push(k("arch", s.tie ? "LM head 和 token embedding 共用同一個矩陣：省參數，輸入和輸出共用同一組梯度。"
      : `LM head 和 embedding 分開（各 ${fmtP(s.V * s.H)} 參數）。`));
    return { infer: I, train: T };
  },
};
