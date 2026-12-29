/* 內建模型裡有幾個用到某個術語（最新趨勢頁用）。第一次呼叫時才把全部 config 轉成 spec，之後重複使用 */
import { PRESETS } from "./modelFiles.js";
import { toSpec } from "./model.js";
import { TERM_BY_ID, applies } from "./glossary.js";

let specs = null;
const all = () => specs ??= Object.values(PRESETS).flatMap(c => { try { const s = toSpec(c); return s.draft ? [] : [s]; } catch (_) { return []; } });
/** {total, rows: [{term, n}]}，多的在前 */
export function usage(ids) {
  const l = all();
  return { total: l.length, rows: ids.map(id => { const term = TERM_BY_ID.get(id); return { term, n: l.filter(s => applies(term, s)).length }; }).sort((a, b) => b.n - a.n) };
}
