/*
 * 術語的內文，依類別分開：{類別: {術語 id: 術語}}，打開一個術語時只下載它那一類。
 * 用 `?computed&split` 引用（說明見 homeData.js）。函式（applies、params）和在圖上找方塊的規則不在這裡，
 * 要用時再載入 glossaryFull.js。
 */
import { TERMS, CATEGORIES } from "./glossary.js";

const text = t => Object.fromEntries(Object.entries(t).filter(([, v]) => typeof v !== "function" && !(v instanceof RegExp)));
export default Object.fromEntries(CATEGORIES.map(c => [c, Object.fromEntries(TERMS.filter(t => t.cat === c).map(t => [t.id, text(t)]))]));
