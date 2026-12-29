/* 內建模型的清單。config 不在這裡：選到模型時用 loadConfig 下載 */
import list from "./modelList.js?computed";
import CONFIGS from "./modelConfigs.js?computed&split";

export const MODELS = list.models, VARIANTS = list.variants;
/** {id: 模型資料}；config、note 的內容和 sources 在 loadConfig 之後才有 */
export const INFO = Object.fromEntries(MODELS.map(m => [m.id, m]));

const jobs = {};
/** 下載一個內建模型的 config（同一個系列一起下載，只下載一次） */
export async function loadConfig(id) {
  const m = INFO[id];
  if (!m.config) {
    const all = (await (jobs[m.family] ??= CONFIGS[m.family]().catch(e => { delete jobs[m.family]; throw e; }))).default;
    for (const [k, v] of Object.entries(all)) Object.assign(INFO[k], v);
  }
  return m.config;
}
