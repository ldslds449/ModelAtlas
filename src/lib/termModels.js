/*
 * 每個技術有哪些內建模型在用（算法見 termUsage.js）：{術語 id: {n, groups: [[系列, [模型在 MODELS 裡的位置]]]}}。
 * 存位置而不是名稱，檔案才不會太大。用 `?computed` 引用（說明見 homeData.js）
 */
import { MODELS, VARIANTS } from "./modelFiles.js";
import { termUsage } from "./termUsage.js";

const at = new Map(MODELS.map((m, i) => [m.id, i]));
export default Object.fromEntries(Object.entries(termUsage(MODELS, VARIANTS)).map(([t, u]) => [t, { n: u.n, groups: u.groups.map(([title, ids]) => [title, ids.map(id => at.get(id))]) }]));
