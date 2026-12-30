/* 多模態模型裡，語言模型權重名稱的前綴（依外層 model_type） */
export const LM_PREFIX = { qwen3_vl: "model.language_model.", qwen3_vl_moe: "model.language_model.", llava: "language_model.model.", gemma3: "language_model.model.", mistral3: "language_model.model." };
LM_PREFIX.llama4 = "language_model.model.";
LM_PREFIX.muse_glimmer = "model.language_model.";
LM_PREFIX.gemma4 = "model.language_model.";
LM_PREFIX.diffusion_gemma = "model.decoder.";
LM_PREFIX.granite4_vision = "model.language_model.";
LM_PREFIX.gemma4_unified = "model.language_model.";
LM_PREFIX.mllama = "model.language_model.";
LM_PREFIX.mistral_large4 = "model.language_model.";
LM_PREFIX.glm5_next = "model.language_model.";
LM_PREFIX.glm_loop = "model.language_model.";
LM_PREFIX.kimi_k31 = "language_model.model.";
LM_PREFIX.kimi_k3 = "language_model.model.";
LM_PREFIX.kimi_k25 = "language_model.model.";
LM_PREFIX.glm_ocr = "model.language_model.";
LM_PREFIX.minicpmv4_7 = "model.language_model.";
LM_PREFIX.minicpmo = "llm.model.";
LM_PREFIX.granite_docling = "model.text_model.";
LM_PREFIX.lfm3_vl = LM_PREFIX.lfm3_omni = "model.language_model.";
LM_PREFIX.minimax_m3_vl = "language_model.model.";
/* Mistral3 的 checkpoint 從 Transformers 5.6 起改存成 model.language_model.* / model.vision_tower.*（Ministral-3 等、Mistral-Small-4（5.3）還是舊名稱） */
export function mistral3NewNames(cfg) {
  const [maj, min] = String(cfg.transformers_version || "0").split(".").map(Number);
  return cfg.model_type === "mistral3" && (maj > 5 || (maj === 5 && min >= 6));
}
