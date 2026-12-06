/* 多模態模型裡，語言模型權重名稱的前綴（依外層 model_type） */
export const LM_PREFIX = { qwen3_vl: "model.language_model.", qwen3_vl_moe: "model.language_model.", llava: "language_model.model.", gemma3: "language_model.model.", mistral3: "language_model.model." };
LM_PREFIX.llama4 = "language_model.model.";
LM_PREFIX.muse_glimmer = "model.language_model.";
LM_PREFIX.gemma4 = "model.language_model.";
LM_PREFIX.gemma4_unified = "model.language_model.";
LM_PREFIX.mllama = "model.language_model.";
LM_PREFIX.mistral_large4 = "model.language_model.";
LM_PREFIX.glm5_next = "model.language_model.";
LM_PREFIX.kimi_k31 = "language_model.model.";
LM_PREFIX.kimi_k25 = "language_model.model.";
LM_PREFIX.minimax_m3_vl = "language_model.model.";
