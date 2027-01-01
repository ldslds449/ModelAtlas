/*
 * 通用 decoder-only 模板（Llama 家族）：Embedding → [Norm → Attention → Norm → MLP/MoE] × L → Norm → LM Head
 * 大部分新的 decoder 模型只要在 VARIANTS 加一行就好；結構真的不同時才新增一個架構檔。
 */
import { root, res, op, grp, par } from "../lib/graph/ir.js";
import { k } from "../lib/keypointTopics.js";
import { attnGrp, gatedMlp, gptOssMoe, lin, mlaGrp, moeGrp, normGrp, embedding, lmHead, layerStack, mlp2 } from "../lib/graph/blocks.js";
import { fmtBytes, fmtP } from "../lib/format.js";
import { makeKv, kvAt } from "../lib/kvcache.js";

/*
 * model_type → 和 Llama 不同的地方（都可以被 config 裡的欄位覆蓋）
 *   qkvBias    q/k/v_proj 有 bias           qkNorm     Q、K 在 RoPE 前做 RMSNorm
 *   gemma      RMSNorm 是 × (1 + w)，embedding × √H     sandwich   attention / FFN 前後都有 norm
 *   fused      qkv_proj、gate_up_proj 合併（Phi-3）      norm       "layer" = LayerNorm
 *   moeNames   "mixtral"：expert 權重叫 w1/w2/w3，放在 block_sparse_moe 下
 *   sharedGate shared expert 有 sigmoid gate（Qwen2-MoE）
 *   correction router 有只用於選擇 expert 的偏差（gate.e_score_correction_bias），分數用 sigmoid（DeepSeek-V3 式）
 *   qGate      q_proj 輸出兩倍寬，另一半過 sigmoid 當 attention 的輸出 gate（config 的 use_gated_attention）
 *   slidingPattern  每 N 層有 1 層Global Attention（Gemma 3），其他層 sliding window
 */
export const VARIANTS = {
  llama: {}, mllama_text_model: {}, mistral: {}, ministral: {}, yi: {}, deepseek: {}, granite: {}, internlm2: {}, cohere: {}, exaone: {}, smollm3: {}, olmo: {}, olmo2: { qkNorm: true },
  mixtral: { moeNames: "mixtral" },
  qwen2: { qkvBias: true }, qwen2_moe: { qkvBias: true, sharedGate: true },
  qwen3: { qkNorm: true }, qwen3_moe: { qkNorm: true },
  gemma: { gemma: true }, gemma2: { gemma: true, sandwich: true, slidingPattern: 2 }, gemma3: { gemma: true, sandwich: true, qkNorm: true, slidingPattern: 6 },
  phi3: { fused: true }, starcoder2: { norm: "layer" }, stablelm: { norm: "layer" }, ministral3: {},
  deepseek_v2: { mla: true }, deepseek_v3: { mla: true }, kimi_k2: { mla: true },
  glm_moe_dsa: { mla: true, dsa: true }, mistral_large4_text: { mla: true, dsa: true }, mistral4: { mla: true },
  deepseek_v32: { mla: true, dsa: true }, xing4_1_flash: { mla: true, dsa: true }, olmo3: { qkNorm: true },
  hunyuan_v1_dense: { qkNorm: true }, hunyuan_v1_moe: { qkNorm: true },
  gpt_oss: {}, glm4_moe: {}, minimax_m2: { qkNorm: true, moeNames: "mixtral" }, llama4_text: {},
  muse_glimmer_text: { sandwich: true, centeredNorm: true },
  mellum: { qkNorm: true }, aion_instruct: { qkNorm: true },
  glm4_moe_lite: { mla: true, correction: true },
  minicpm5_moe: { correction: true, qGate: true },
  glm_ocr_text: { fused: "ffn", sandwich: true, glmNorms: true },
  deepseek_ocr: { sharedExperts: true },   // DeepSeek-V2 的小型 MoE，但 use_mla = false：一般的 MHA
  paddleocr_vl: {}, granite_docling_text: {}, granite4_vision_text: {},
};

/* 每一層的 key：attention 種類，有 dense / MoE 混合時再加上「|dense」「|moe」 */
const stackTypes = s => s.ffnTypes ? s.ffnTypes.map((f, i) => `${s.layerTypes?.[i] || ""}|${f}`) : s.layerTypes;

/** DASH router（Unlimited-OCR-2）：每個區塊先濃縮成一個摘要 key，再用 1.5-entmax 決定每個 query 要讀哪些遠處區塊 */
function dashRouter(s, x, P) {
  const { block, topk, dim, local, imageOnly } = s.dash, [B, T, H] = x, k = [B, T, dim], nb = `T/${block}`, z = [B, T, nb];
  const project = name => [lin(name + "_proj", `${P}.${name}_proj`, H, dim, x, false), normGrp(s, name + "_norm (RMSNorm)", `${P}.${name}_norm`, k),
    op("RoPE", { kind: "rope", shape: k, sub: "影像 token 依頁面座標旋轉" })];
  return grp("DASH Router", { kind: "attn", shape: [B, T, topk], sub: `${block} 個 token 一個區塊，每個 query 選 ${topk} 個遠處區塊` }, [
    par([{ label: "Q", c: project("q") }, { label: "K", c: [...project("k"),
      op("區塊摘要", { kind: "mm", shape: [B, nb, dim], sub: "區塊內用 head_cls 做 softmax 加權平均", w: [[P + ".head_cls", [dim]]] })] }]),
    op("Q · 摘要ᵀ", { kind: "mm", shape: z, sub: `只算 local window（${local} 個區塊）以外${imageOnly ? "、含影像的" : "的"}區塊` }),
    op("1.5-entmax → prior", { kind: "sm", shape: z, sub: "多數區塊的機率剛好是 0" }),
    op(`top-${topk} 區塊`, { kind: "sm", shape: [B, T, topk], sub: "log(prior) 減去平均後加到 attention 分數，router 因此可以直接用語言模型的 loss 訓練" })]);
}

export default {
  id: "decoder",
  name: "Decoder-only（Llama 家族）",
  match: () => true, // 放在註冊表最後：其他架構都不符合時用這個
  spec(c, cfg, { mt, warnings }) {
    const H = c.hidden_size, L = c.num_hidden_layers, nh = c.num_attention_heads;
    if (!H || !L || !nh) throw new Error(`無法從 config 讀出 hidden_size / num_hidden_layers / num_attention_heads（model_type = ${mt || "未知"}）。`);
    const V = VARIANTS[mt];
    if (!V) warnings.push(`model_type「${mt}」沒有專屬模板，先用通用 decoder 模板畫，細節可能不準。請對照「權重」分頁的實際權重。`);
    const v = V || {};
    const llama4 = mt === "llama4_text", muse = mt === "muse_glimmer_text";
    if (!v.mla && (c.kv_lora_rank || c.q_lora_rank)) warnings.push("通用模板以一般 attention 顯示，沒有畫出這個模型的 KV 低秩壓縮或稀疏注意力。");
    const experts = c.num_local_experts ?? c.num_experts ?? c.n_routed_experts ?? 0;
    const rope = c.rope_scaling || c.rope_parameters || {}, rp = rope.full_attention ?? rope;   // 有些模型依層的種類分開寫（full_attention / sliding_attention）
    const s = {
      H, L, nh, nkv: c.num_key_value_heads ?? nh, hd: c.head_dim ?? (H / nh), I: c.intermediate_size, V: c.vocab_size, maxPos: c.max_position_embeddings,
      act: c.hidden_act || c.hidden_activation || "silu", norm: v.norm || "rms",
      eps: c.rms_norm_eps ?? c.layer_norm_eps ?? c.norm_eps ?? c.norm_epsilon ?? 1e-6,
      ropeTheta: c.rope_theta ?? rp.rope_theta ?? 10000, ropeType: [rp.rope_type || rp.type].find(t => t && t !== "default") ?? null,
      qkvBias: c.attention_bias ?? c.use_bias ?? !!v.qkvBias, oBias: c.attention_bias ?? c.use_bias ?? false, mlpBias: c.mlp_bias ?? c.use_bias ?? false,
      qkNorm: !llama4 && (c.use_qk_norm ?? !!v.qkNorm),
      // text_config 優先：Qwen3-VL-4B-*-FP8 頂層 false、text_config true，header 證實 checkpoint 沒有 lm_head.weight。
      // tools/trace_model.py 的 sync_tie 用同一個規則。
      tie: c.tie_word_embeddings ?? cfg.tie_word_embeddings ?? (mt === "ministral3" || mt === "deepseek_ocr" ? false : true),   // 這兩種的 config 類別預設是 false
      qkNormBeforeSplit: mt === "olmo3" || (mt === "minimax_m2" && c.qk_norm_type !== "per_head"),
      rotaryDim: c.rotary_dim,
      sliding: (c.sliding_window && c.use_sliding_window !== false) ? c.sliding_window : null,
      gemma: !!v.gemma, centeredNorm: !!v.centeredNorm, sandwich: !!v.sandwich, postEps: c.post_norm_eps,
      attnScale: c.query_pre_attn_scalar ?? null, attnSoftcap: c.attn_logit_softcapping ?? null, finalSoftcap: c.final_logit_softcapping ?? null,
      fused: v.fused === true, fusedFfn: v.fused === "ffn", glmNorms: !!v.glmNorms, qGate: !!v.qGate && c.use_gated_attention !== false,
      ropeLocal: rope.sliding_attention ?? null,
      // Granite 的固定倍率：embedding、residual 分支、logit
      embMult: c.embedding_multiplier && c.embedding_multiplier !== 1 ? c.embedding_multiplier : null,
      resMult: c.residual_multiplier && c.residual_multiplier !== 1 ? c.residual_multiplier : null,
      logitDiv: c.logits_scaling && c.logits_scaling !== 1 ? c.logits_scaling : null,
      gptOss: mt === "gpt_oss", swigluLimit: c.swiglu_limit,
      mxfp4: c.quantization_config?.quant_method === "mxfp4",
      llama4, muse, chunk: c.attention_chunk_size, weightlessQkNorm: llama4 && c.use_qk_norm,
      qkScale: muse ? c.qk_scale_factor ?? null : null, outMult: muse ? c.output_multiplier ?? null : null,
      mla: v.mla && { qRank: c.q_lora_rank, kvRank: c.kv_lora_rank, nope: c.qk_nope_head_dim, rotary: c.qk_rope_head_dim, value: c.v_head_dim },
      moe: experts ? { E: experts, k: c.num_experts_per_tok ?? c.moe_topk?.[0] ?? 2,
        I: Array.isArray(c.moe_intermediate_size) ? c.moe_intermediate_size[0] : c.moe_intermediate_size ?? c.intermediate_size,
        sharedI: llama4 ? c.intermediate_size : c.shared_expert_intermediate_size ?? (c.num_shared_expert?.[0] ?? c.n_shared_experts ?? 0) * (c.moe_intermediate_size && !Array.isArray(c.moe_intermediate_size) ? c.moe_intermediate_size : c.intermediate_size),
        sharedN: llama4 ? 1 : c.n_shared_experts ?? c.num_shared_expert?.[0] ?? (c.shared_expert_intermediate_size ? 1 : 0),
        // Qwen3-VL-MoE 的 checkpoint 把 experts 疊成 gate_up_proj [E, H, 2I]、down_proj [E, I, H]（safetensors header 確認，235B / FP8 也一樣）
        // Mistral-Small-4 的 checkpoint 也是疊起來存，但是 [out, in] 的順序：gate_up_proj [E, 2I, H]、down_proj [E, H, I]
        stacked: llama4 || cfg.model_type === "qwen3_vl_moe" || mt === "mistral4", inOutExperts: llama4 || cfg.model_type === "qwen3_vl_moe", transposeExperts: llama4,
        correctionBias: v.correction || !!c.router_correction_bias || (mt === "minimax_m2" && c.use_routing_bias !== false) || cfg.model_type === "kimi_k25",
        correctionPath: v.correction || c.router_correction_bias || cfg.model_type === "kimi_k25" ? ".gate.e_score_correction_bias" : null,
        sharedName: v.mla || v.correction || v.sharedExperts || mt === "glm4_moe" ? ".shared_experts" : null,
        sharedGate: !!v.sharedGate, mixtral: v.moeNames === "mixtral",
        // router：softmax / sigmoid、選完 top-k 後要不要重新正規化、分組路由（DeepSeek-V3）、訓練時的負載平衡 loss
        router: c.scoring_func || (llama4 || v.correction || mt === "deepseek_v3" || mt === "kimi_k2" ? "sigmoid" : "softmax"), normTopk: c.norm_topk_prob ?? (v.moeNames === "mixtral" ? true : null),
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
    if (mt === "hunyuan_v1_moe") {
      s.moe.I = c.intermediate_size;
      s.moe.sharedN = 1;
      s.moe.sharedI = c.intermediate_size;
      s.moe.routerPath = ".gate.wg";
      s.moe.sharedName = ".shared_mlp";
      s.moeLayers = Array.from({ length: L }, (_, i) => {
        const m = s.moe;
        return { ...m, k: Array.isArray(c.moe_topk) ? c.moe_topk[i] : c.moe_topk };
      });
      s.moe = s.moeLayers.find(m => m.k !== s.moeLayers[0].k) ?? s.moeLayers[0];
    }
    // 每一層的種類：有 layer_types 就用，否則依 sliding window 的規則產生
    s.layerTypes = c.layer_types || (s.slidingPattern ? Array.from({ length: L }, (_, i) => (i + 1) % s.slidingPattern ? "sliding_attention" : "full_attention") : null);
    if (mt === "smollm3" && c.no_rope_layers) s.layerTypes = c.no_rope_layers.map(on => on ? "full_attention" : "no_rope");
    if (v.dsa) {
      const mistral4 = mt === "mistral_large4_text";
      s.dsa = { heads: c.index_n_heads, width: c.index_head_dim, topk: c.index_topk, inputNorm: mistral4 };
      const indexerTypes = c.indexer_types ?? Array(L).fill("full");
      s.layerTypes = indexerTypes.map((kind, i) => [
        kind, c.no_rope_layers?.[i] === 0 ? "no-rope" : "rope",
        c.kv_source_layers && c.kv_source_layers[i] !== i ? "shared-kv" : "own-kv",
      ].join("/"));
      s.moe.correctionBias = !mistral4;
      s.moe.correctionPath = ".gate.e_score_correction_bias";
      if (mistral4) {
        s.moe.router = "sigmoid";
        s.moe.expertNames = { gate: "w1", down: "w2", up: "w3" };
      }
      if (c.mlp_layer_types) s.ffnTypes = c.mlp_layer_types.map(type => type === "dense" ? "dense" : "moe");
    }
    const sparse = c.sparse_attention_config;
    if (sparse?.use_sparse_attention && sparse.dash_router) {
      s.dash = { block: sparse.sparse_block_size, local: sparse.sparse_local_block, topk: sparse.dash_topk_blocks, dim: sparse.sparse_index_dim, imageOnly: sparse.dash_image_only };
      s.unused = [/\.self_attn\.indexer\./];   // 前一個訓練階段（DSA 式 indexer）的權重，換成 DASH router 之後不再用
    }
    if (c.cross_attention_layers) {
      s.layerTypes = Array.from({ length: L }, (_, i) => c.cross_attention_layers.includes(i) ? "cross_attention" : "full_attention");
      s.embeddingV = s.V + 8;
    }
    if (llama4) {
      s.I = c.intermediate_size_mlp;
      s.ffnTypes = Array.from({ length: L }, (_, i) => c.moe_layers.includes(i) ? "moe" : "dense");
      s.layerTypes = c.no_rope_layers.map(on => on ? "chunked_attention" : "no_rope");
    }
    return s;
  },
  build(s) {
    const B = "B", T = "T", x = [B, T, s.H];
    const dashOpts = path => s.dash && { indexer: dashRouter(s, x, path + ".dash_router"), title: "Sparse Self-Attention",
      keys: `min(T,${(s.dash.local + s.dash.topk) * s.dash.block})`,
      mask: ["+ causal mask + log(prior)", `最近 ${s.dash.local * s.dash.block} 個 token 不加分數，選中的遠處區塊加上 log(prior)`] };
    const nn = s.norm === "rms" ? "RMSNorm" : "LayerNorm";
    const layer = (key, start, count, idx) => {
      const [type, ffnType] = s.moeLayers ? [null, null] : s.ffnTypes ? key.split("|") : [key, null];
      const dense = ffnType === "dense";
      const L = `model.layers.${idx}`;
      const local = type === "sliding_attention" || type === "chunked_attention";
      const ss = type && !local ? { ...s, sliding: null }   // 全域層：不畫 sliding window
        : local && s.ropeLocal ? { ...s, ropeTheta: s.ropeLocal.rope_theta ?? s.ropeTheta, ropeType: [s.ropeLocal.rope_type].find(t => t && t !== "default") ?? null } : { ...s };
      const noRope = s.dsa && type.includes("/no-rope/");
      if (noRope) ss.mla = { ...s.mla, nope: s.mla.nope + s.mla.rotary, rotary: 0 };
      const ffnPath = L + (s.llama4 ? ".feed_forward" : ".mlp");
      const post = s.postEps == null ? s : { ...s, eps: s.postEps };
      if (type === "cross_attention") {
        const gate = (name, sub) => op("× tanh(gate)", { kind: "ew", shape: x, sub,
          w: [[L + ".cross_attn_" + name + "_gate", [1]]] });
        return grp("Cross-Attention Decoder Layer", { kind: "layer", shape: x, repeat: count, rvar: "i" }, [
          res(normGrp(s, nn, L + ".input_layernorm", x),
            attnGrp({ ...s, qkNorm: true }, x, { P: L + ".cross_attn", title: "Vision Cross-Attention",
              names: { q: "q_proj", k: "k_proj", v: "v_proj", o: "o_proj" }, bias: {}, memory: [B, "P", s.H],
              mask: ["+ cross-attention mask", "依文字位置選擇可讀取的影像區塊"] }),
            gate("attn", "K、V 來自視覺分支")),
          res(normGrp(s, nn, L + ".post_attention_layernorm", x), gatedMlp(s, x, ffnPath, s.I),
            gate("mlp", "遮掉缺少影像輸入的位置")),
        ]);
      }
      const attn = s.mla ? mlaGrp(ss, x, L + ".self_attn", s.dsa ? {
        dsa: { ...s.dsa, reuse: type.startsWith("shared/") },
        rope: !noRope, sharedKv: type.endsWith("/shared-kv"), queryScale: s.dsa.inputNorm,
      } : undefined) :
        attnGrp(ss, x, { P: L + ".self_attn", names: s.fused ? { q: "q", k: "k", v: "v", o: "o_proj" } : { q: "q_proj", k: "k_proj", v: "v_proj", o: "o_proj" },
          title: type === "no_rope" || (s.muse && type === "full_attention") ? "NoPE Self-Attention" : undefined,
          rope: type !== "no_rope" && !(s.muse && type === "full_attention"), causal: true,
          mask: type === "chunked_attention" ? ["+ chunked causal mask", `每區塊 ${s.chunk} tokens`]
            : s.bidirectional && type === "full_attention" ? ["+ 雙向 mask", "文字看整段文字，問題看文字和自己這一題（sliding window 層仍是 causal）"] : null,
          weightlessQkNorm: s.weightlessQkNorm && type === "chunked_attention", attnGate: s.muse ? s.nh * s.hd : 0, qGate: s.qGate,
          qkPreNorm: s.muse && { scale: s.qkScale },
          qkNormBeforeSplit: s.qkNormBeforeSplit, rotaryDim: s.rotaryDim,
          qNormName: s.mt.startsWith("hunyuan_v1_") ? "query_layernorm" : undefined,
          kNormName: s.mt.startsWith("hunyuan_v1_") ? "key_layernorm" : undefined,
          bias: { qkv: s.qkvBias, o: s.oBias }, fused: s.fused ? "qkv_proj" : null, sinks: s.gptOss, ...dashOpts(L + ".self_attn") });
      const ffn = s.moe && !dense ? (s.gptOss ? gptOssMoe : moeGrp)(
        s.moeLayers ? { ...s, moe: s.moeLayers[start] } : s, x, ffnPath) : s.mt === "starcoder2"
        ? mlp2(s, x, { P: ffnPath, up: "c_fc", down: "c_proj", I: s.I, bias: s.mlpBias })
        : gatedMlp(s.fusedFfn ? { ...s, fused: true } : s, x, ffnPath, s.I);
      const mult = s.resMult && op(`× ${s.resMult}`, { kind: "ew", shape: x, sub: "residual multiplier" });
      const title = (type ? (local ? "Decoder Layer（local）" : "Decoder Layer（global）") : "Decoder Layer") + (dense ? "（dense FFN）" : "");
      const body = s.mt === "olmo3" ? [
        res(attn, normGrp(s, nn, L + ".post_attention_layernorm", x)),
        res(ffn, normGrp(s, nn, L + ".post_feedforward_layernorm", x)),
      ] : s.glmNorms ? [   // GLM-4 / GLM-OCR：前後都有 norm，但後面的 norm 叫 post_self_attn_layernorm / post_mlp_layernorm
        res(normGrp(s, nn, L + ".input_layernorm", x), attn, normGrp(s, "RMSNorm (post-attn)", L + ".post_self_attn_layernorm", x)),
        res(normGrp(s, nn, L + ".post_attention_layernorm", x), ffn, normGrp(s, "RMSNorm (post-ffn)", L + ".post_mlp_layernorm", x)),
      ] : [
        res(normGrp(s, nn, L + ".input_layernorm", x), attn, mult, s.sandwich && normGrp(post, "RMSNorm (post-attn)", L + ".post_attention_layernorm", x)),
        res(normGrp(s, nn, L + (s.sandwich ? ".pre_feedforward_layernorm" : ".post_attention_layernorm"), x), ffn, mult,
          s.sandwich && normGrp(post, "RMSNorm (post-ffn)", L + ".post_feedforward_layernorm", x)),
      ];
      return grp(title, { kind: "layer", shape: x, repeat: count > 1 ? count : undefined, rvar: "i",
        sub: [count === 1 ? `第 ${start + 1} 層` : "", type === "chunked_attention" ? `chunk ${s.chunk}` : local ? `sliding window ${s.sliding}` : type ? "看全部 token" : s.sliding ? `sliding window ${s.sliding}` : ""].filter(Boolean).join(" · ") }, body);
    };
    return root(
      op("input_ids", { kind: "io", shape: [B, T] }),
      s.muse ? grp("Token Embedding", { kind: "emb", shape: x, sub: "查表後再做一次 RMSNorm" }, [   // 只作用在文字；影像特徵有自己的 RMSNorm
        embedding(s, x, "model.embed_tokens.weight", "Embedding 查表"),
        op("RMSNorm（無權重）", { kind: "norm", shape: x })])
        : embedding(s.embeddingV ? { ...s, V: s.embeddingV } : s, x, "model.embed_tokens.weight"),
      s.dsa?.inputNorm && op("LeRoPE", { kind: "rope", shape: x,
        sub: "用學得的係數調整各旋轉頻率", w: [["lerope.alpha", [s.mla.rotary / 2]]] }),
      s.embMult && op(`× ${s.embMult}`, { kind: "ew", shape: x, sub: "embedding multiplier" }),
      s.gemma && op(`× √${s.H}`, { kind: "ew", shape: x, sub: "embedding 縮放" }),
      s.moeLayers ? layerStack(s.moeLayers.map(m => m.k), layer, { x })
        : stackTypes(s) ? layerStack(stackTypes(s), layer, { x }) : layer(null, 0, s.L, "{i}"),
      normGrp(s, "Final " + nn, "model.norm", x),
      lmHead(s, x),
      s.logitDiv && op(`÷ ${s.logitDiv}`, { kind: "ew", shape: [B, T, s.V], sub: "logits scaling" }),
      s.outMult && op("× output multiplier", { kind: "ew", shape: [B, T, s.V], sub: `logit × ${+s.outMult.toFixed(4)}` }),
      s.finalSoftcap && op("logit soft-cap", { kind: "ew", shape: [B, T, s.V], sub: `${s.finalSoftcap} · tanh(x / ${s.finalSoftcap})` }),
      op("logits", { kind: "io", shape: [B, T, s.V] }));
  },
  /** KV cache 明細（見 lib/kvcache.js）：full attention 層存完整 context，sliding window 層最多存 window 個 token */
  kv(s) {
    if (s.mla) {
      const { kvRank, rotary, nope, value } = s.mla;
      const mlaLayers = s.dsa ? s.layerTypes.filter(type => type.endsWith("/own-kv")).length : s.L;
      const indexLayers = s.dsa ? s.layerTypes.filter(type => type.startsWith("full/")).length : 0;
      return makeKv([{ name: "MLA", layers: mlaLayers, elems: kvRank + rotary, what: `${kvRank} + ${rotary}` },
        { name: "DSA indexer", layers: indexLayers, elems: s.dsa?.width ?? 0, what: "每個 token 的索引 key" }],
        [], { full: 2 * s.L * s.nh * (nope + rotary + value) });
    }
    const types = s.layerTypes || Array(s.L).fill(s.sliding ? "sliding_attention" : "full_attention");
    const nS = s.sliding ? types.filter(t => t === "sliding_attention").length : 0;
    const nLin = types.filter(t => t === "linear_attention").length;
    const nCross = types.filter(t => t === "cross_attention").length;
    const e = 2 * s.nkv * s.hd, what = `2（K 和 V）× ${s.nkv} 個 KV head × head_dim ${s.hd}`;
    return makeKv([
      { name: nS || nCross ? "Full attention 層" : "Attention 層", layers: s.L - nS - nLin - nCross, elems: e, what },
      { name: "Sliding window 層", layers: nS, elems: e, what, window: s.sliding },
    ], [], {
      mha: 2 * (s.L - nCross) * s.nh * s.hd * 2,
      notes: [
        ...(nLin ? [`有 ${nLin} 層 linear attention，通用模板不知道它們的狀態大小，沒有算進去。`] : []),
        ...(nCross ? [`${nCross} 層交叉注意力另外快取影像的 K、V，大小依影像 token 數而定。`] : []),
      ],
    });
  },
  keyPoints(s, { kv, moe }) {
    const I = [], T = [], kb = fmtBytes;
    const kind = s.nkv === s.nh ? "MHA" : s.nkv === 1 ? "MQA" : `GQA（${s.nh / s.nkv} 個 Q head 共用 1 組 KV）`;
    // 推論
    const sw = kv.cache.find(g => g.window);
    I.push(k("mem", `${s.mla ? "MLA 壓縮" : kind}：KV cache 32K context ≈ ${kb(kvAt(kv, 32768))}${!s.mla && s.nkv < s.nh ? `，是 MHA 的 ${s.nkv}/${s.nh}` : ""}。`
      + (sw ? ` ${sw.layers === s.L ? "每一層都" : `${s.L} 層裡有 ${sw.layers} 層`}是 sliding window ${s.sliding}，這些層的 KV cache 最多只存 ${s.sliding} 個 token${kvAt(kv, 32768) < kv.perTok * 32768 ? `（不然會是 ${kb(kv.perTok * 32768)}）` : ""}。` : "")));
    if (s.moe) I.push(k("cost", `MoE：每個 token 只算 ${s.moe.k} / ${s.moe.E} 個 expert${s.moe.sharedI ? " + shared expert" : ""}，啟用 ${fmtP(moe.active)}（總參數的 ${(moe.active / moe.total * 100).toFixed(0)}%）；batch 大時不同 token 會用到不同 expert，頻寬需求接近 dense。`));
    I.push(k("ctx", s.mrope ? `位置編碼是 M-RoPE：head 維度分給時間 / 高 / 寬 ${s.mrope.section.join("/")}，θ = ${s.ropeTheta}，最長 ${s.maxPos}。`
      : `RoPE θ = ${s.ropeTheta}${s.ropeType ? `，用 ${s.ropeType} 延長 context` : ""}，最長 ${s.maxPos}。`));
    if (s.finalSoftcap) I.push(k("arch", `輸出 logit 經過 tanh soft-cap（${s.finalSoftcap}），取樣前的分數不會超過 ±${s.finalSoftcap}。`));
    // 訓練
    if (s.qkNorm) T.push(k("stable", "Q、K 在 RoPE 前各做一次 RMSNorm（QK-Norm），避免 attention logit 變得太大，訓練比較穩定。"));
    if (s.muse) T.push(k("stable", `Q、K 在 RoPE 前各做一次沒有權重的 RMSNorm${s.qkScale ? `，Q 再乘固定倍率 ${s.qkScale}` : ""}，attention logit 的大小因此有上限。`));
    if (s.qGate) T.push(k("arch", "q_proj 的輸出有兩倍寬：一半是 query，另一半過 sigmoid 當輸出 gate，讓模型決定這一層 attention 的結果要放多少進 residual。"));
    if (s.resMult) T.push(k("stable", `每個 sub-block 的輸出先乘 ${s.resMult} 再加回 residual，深層的數值不會一路變大。`));
    if (s.sandwich) T.push(k("stable", "每個 sub-block 前後都有 RMSNorm（sandwich norm），控制 residual 的數值大小。"));
    if (s.attnSoftcap) T.push(k("stable", `attention logit 用 tanh soft-cap（${s.attnSoftcap}）限制，防止訓練時 logit 爆大。`));
    if (s.gemma) T.push(k("stable", `RMSNorm 寫成 × (1 + w)，w 從 0 開始；embedding 乘上 √${s.H}，讓輸入和 hidden state 的大小相近。`));
    if (s.moe) T.push(k("obj", `MoE 的 router 要學會分配 token：${s.moe.auxCoef != null ? `負載平衡 loss 係數 ${s.moe.auxCoef}，` : "通常加負載平衡 loss，"}避免少數 expert 被用爆、其他 expert 學不到東西。${s.ffnTypes ? ` 其中 ${s.ffnTypes.filter(f => f === "dense").length} 層是 dense FFN。` : ""}`));
    if (!s.decision) T.push(k("arch", s.tie ? "LM head 和 token embedding 共用同一個矩陣：省參數，輸入和輸出共用同一組梯度。"
      : `LM head 和 embedding 分開（各 ${fmtP(s.V * s.H)} 參數）。`));
    return { infer: I, train: T };
  },
};
