/* 全部內建模型（含 config）：models/ 底下每個模型一個 JSON 檔（格式見 modelData.js）。只在打包時用，網頁用 presets.js */
import { buildModels } from "./modelData.js";

const files = import.meta.glob("/models/**/*.json", { eager: true, import: "default" });
const data = buildModels(files);
for (const [f, e] of data.errors) console.warn(`[models] ${f}：${e}`);

export const { MODELS, PRESETS, INFO, VARIANTS } = data;
