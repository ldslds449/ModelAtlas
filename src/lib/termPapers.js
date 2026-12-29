/*
 * 術語頁列出的論文，重點和新的在前：{術語 id: {list: [[arXiv id, 短名稱, 年份, 標題]], more: 還有沒有}}。
 * 用 `?computed` 引用（說明見 homeData.js），術語百科才不用下載整個論文庫。
 */
import { TERMS } from "./glossary.js";
import { notesFor } from "./papers.js";

const SHOWN = 8;
export default Object.fromEntries(TERMS.map(t => [t.id, notesFor(t.id).toSorted((a, b) => b.key - a.key || b.date.localeCompare(a.date))]).filter(([, l]) => l.length)
  .map(([id, l]) => [id, { list: l.slice(0, SHOWN).map(p => [p.id, p.name, p.date.slice(0, 4), p.title]), more: l.length > SHOWN }]));
