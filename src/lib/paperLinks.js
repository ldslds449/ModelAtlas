/*
 * 其他頁面引用論文時要顯示的名稱，和趨勢引用了哪些論文。用 `?computed` 引用（說明見 homeData.js），
 * 術語百科和最新趨勢才不用下載整個論文庫，論文庫也不用下載趨勢的內文。
 */
import { TERMS } from "./glossary.js";
import { PAPER_BY_ID, notesFor } from "./papers.js";
import { TRENDS } from "./trends.js";

const SHOWN = 8;
export default {
  /** 趨勢引用的論文：{arXiv id: 短名稱} */
  names: Object.fromEntries(TRENDS.flatMap(t => t.papers).map(id => [id, PAPER_BY_ID.get(id).name])),
  /** 術語頁列出的論文，重點和新的在前：{術語 id: {list: [[arXiv id, 短名稱, 年份, 標題]], more: 還有沒有}} */
  terms: Object.fromEntries(TERMS.map(t => [t.id, notesFor(t.id).toSorted((a, b) => b.key - a.key || b.date.localeCompare(a.date))]).filter(([, l]) => l.length)
    .map(([id, l]) => [id, { list: l.slice(0, SHOWN).map(p => [p.id, p.name, p.date.slice(0, 4), p.title]), more: l.length > SHOWN }])),
};
