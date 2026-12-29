/* 最新趨勢頁引用的術語、論文名稱和模型統計。用 `?computed` 引用（說明見 homeData.js） */
import { TERM_BY_ID } from "./glossary.js";
import { shortName } from "./glossaryNav.js";
import { PAPER_BY_ID } from "./papers.js";
import { usage } from "./libraryStats.js";
import { TRENDS } from "./trends.js";

const stats = TRENDS.filter(t => t.count.length).map(t => [t.id, usage(t.count)]);
export default {
  /** {術語 id: 短名稱} */
  terms: Object.fromEntries(TRENDS.flatMap(t => t.terms).map(id => [id, shortName(TERM_BY_ID.get(id))])),
  /** {arXiv id: 短名稱} */
  papers: Object.fromEntries(TRENDS.flatMap(t => t.papers).map(id => [id, PAPER_BY_ID.get(id).name])),
  /** 內建模型總數，和每則趨勢的術語各有幾個模型在用：{趨勢 id: [[短名稱, 模型數]]} */
  total: stats[0][1].total,
  stats: Object.fromEntries(stats.map(([id, u]) => [id, u.rows.map(r => [shortName(r.term), r.n])])),
};
