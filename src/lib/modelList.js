/* 模型選單要用的資料，不含 config。用 `?computed` 引用（說明見 homeData.js） */
import { MODELS, INFO, VARIANTS } from "./modelFiles.js";
import { modalities } from "./modelData.js";
import { configDtype } from "./tensors.js";

export default {
  models: MODELS.map(m => ({
    id: m.id, family: m.family, modalities: modalities(m), revision: m.revision, weightDir: m.weightDir, base: INFO[m.id].base,
    quant: m.config.quantization_config ? String(m.config.quantization_config.quant_method).toUpperCase() : undefined,
    note: m.note ? true : undefined,   // 有推測的數值；內容和 config 一起下載
    dtype: VARIANTS[m.id] ? configDtype(m.config) : undefined,   // 有官方量化版時，精度選單要顯示原始模型的精度
  })),
  variants: VARIANTS,
};
