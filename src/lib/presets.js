/* 內建範例：models/ 底下每個模型一個 JSON 檔（格式見 modelData.js），打包時全部讀進來 */
import { buildModels } from "./modelData.js";

const files = import.meta.glob("/models/**/*.json", { eager: true, import: "default" });
const data = buildModels(files);
for (const [f, e] of data.errors) console.warn(`[models] ${f}：${e}`);

export const { MODELS, PRESETS, INFO, VARIANTS } = data;
