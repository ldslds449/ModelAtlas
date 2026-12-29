/* 模型的 config，依系列分開：{系列: {模型 id: {config, note, sources}}}。用 `?computed&split` 引用（說明見 homeData.js），選到模型才下載它的系列 */
import { MODELS } from "./modelFiles.js";

const out = {};
for (const { id, family, config, note, sources } of MODELS) (out[family] ??= {})[id] = { config, note, sources };
export default out;
