/* 各架構共用的 config 處理 */

/* 多模態模型的 text_config / vision_config 常常只寫和預設值不同的欄位，這裡補上 Transformers 的預設值 */
export const CFG_DEFAULTS = {
  llama:{hidden_size:4096,intermediate_size:11008,num_hidden_layers:32,num_attention_heads:32,vocab_size:32000,max_position_embeddings:2048,rms_norm_eps:1e-6,tie_word_embeddings:false,hidden_act:"silu"},
  mistral:{hidden_size:4096,intermediate_size:14336,num_hidden_layers:32,num_attention_heads:32,num_key_value_heads:8,vocab_size:32000,max_position_embeddings:32768,rms_norm_eps:1e-6,tie_word_embeddings:false,hidden_act:"silu",rope_theta:10000},
  gemma3_text:{hidden_size:2304,intermediate_size:9216,num_hidden_layers:26,num_attention_heads:8,num_key_value_heads:4,head_dim:256,vocab_size:262208,query_pre_attn_scalar:256,sliding_window:4096,rope_theta:1000000,rms_norm_eps:1e-6,hidden_activation:"gelu_pytorch_tanh",max_position_embeddings:131072},
  clip_vision_model:{hidden_size:768,intermediate_size:3072,num_hidden_layers:12,num_attention_heads:12,image_size:224,patch_size:32,hidden_act:"quick_gelu",layer_norm_eps:1e-5,num_channels:3},
  siglip_vision_model:{hidden_size:768,intermediate_size:3072,num_hidden_layers:12,num_attention_heads:12,image_size:224,patch_size:16,hidden_act:"gelu_pytorch_tanh",layer_norm_eps:1e-6,num_channels:3,vision_use_head:true},
  qwen2_vl:{depth:32,embed_dim:1280,mlp_ratio:4,num_heads:16,patch_size:14,spatial_merge_size:2,temporal_patch_size:2},
  qwen2_5_vl:{depth:32,hidden_size:1280,intermediate_size:3420,num_heads:16,patch_size:14,spatial_merge_size:2,temporal_patch_size:2,window_size:112,fullatt_block_indexes:[7,15,23,31]},
  qwen3_vl:{depth:27,hidden_size:1152,hidden_act:"gelu_pytorch_tanh",intermediate_size:4304,num_heads:16,in_channels:3,patch_size:16,spatial_merge_size:2,temporal_patch_size:2,out_hidden_size:3584,num_position_embeddings:2304,deepstack_visual_indexes:[8,16,24]},
  qwen4_vision:{depth:27,hidden_size:1152,hidden_act:"gelu_pytorch_tanh",intermediate_size:4304,num_heads:16,in_channels:3,patch_size:16,spatial_merge_size:2,temporal_patch_size:2,out_hidden_size:2048,num_position_embeddings:2304},
};
CFG_DEFAULTS.qwen4_moe_vision = CFG_DEFAULTS.qwen4_exp_vision = CFG_DEFAULTS.qwen4_vision;
CFG_DEFAULTS.qwen3_vl_moe = CFG_DEFAULTS.qwen3_vl;
CFG_DEFAULTS.qwen2_vl_vision = CFG_DEFAULTS.qwen2_vl;
CFG_DEFAULTS.qwen2_5_vl_vision = CFG_DEFAULTS.qwen2_5_vl;
export const withDefaults = c => c ? {...(CFG_DEFAULTS[c.model_type]||{}), ...c} : c;
/* 多模態模型裡的語言模型 → 對應的純文字模板 */
export const TEXT_TYPE = {qwen2_vl:"qwen2",qwen2_vl_text:"qwen2",qwen2_5_vl:"qwen2",qwen2_5_vl_text:"qwen2",qwen3_vl:"qwen3",qwen3_vl_text:"qwen3",qwen3_vl_moe:"qwen3_moe",qwen3_vl_moe_text:"qwen3_moe",qwen3_omni_moe_text:"qwen3_moe",gemma3_text:"gemma3",mistral3:"mistral",llava:"llama",
  deepseek_vl_v2:"deepseek_ocr",unlimited_ocr:"deepseek_ocr","unlimited-ocr":"deepseek_ocr"};

/** 多模態模型：把 text_config 合併到最外層，回傳 {c, mt}（mt 已轉成純文字模板的 model_type） */
export function mergeText(cfg) {
  const tc = withDefaults(cfg.text_config);
  const c = tc ? { ...cfg, ...tc } : cfg;
  // MiniCPM-o：語言模型的欄位直接寫在最外層，種類寫在 text_model_type
  let mt = String((!tc && cfg.text_model_type) || c.model_type || "").toLowerCase();
  mt = TEXT_TYPE[mt] || mt;
  return { c, mt };
}
