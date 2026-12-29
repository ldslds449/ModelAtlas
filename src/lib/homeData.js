/*
 * 入口頁要顯示的數字和標題。用 `import home from "./homeData.js?computed"` 引用：
 * 在打包時算好，只把結果放進網頁（見 vite.config.js 的 computed），入口頁才不用下載整份術語和論文。
 */
import { TERM_BY_ID, CORE_TERMS } from "./glossary.js";
import { LIBRARY, TOPICS } from "./papers.js";
import { TRENDS, AREAS, UPDATED } from "./trends.js";
import { COMPARISONS } from "./comparisons.js";
import { SECTIONS, CAT_COLOR } from "./glossaryNav.js";

// 入口直接列出比較常被查的術語
const POPULAR = ["kvcache", "gqa", "mla", "moe", "rope", "sliding", "linear-attn", "prefill-decode", "flash-attention", "speculative", "kquant", "lora"];

export default {
  terms: CORE_TERMS.length,
  popular: POPULAR.map(id => TERM_BY_ID.get(id)).filter(Boolean)
    .map(t => ({ id: t.id, label: t.abbr && t.abbr.length <= 8 ? t.abbr : t.name, color: CAT_COLOR[t.cat], summary: t.summary })),
  // 類別連到它的第一個術語
  sections: SECTIONS.map(s => ({ title: s.title, cats: s.cats.map(c => ({ name: c, color: CAT_COLOR[c], first: CORE_TERMS.find(t => t.cat === c)?.id })) })),
  comparisons: COMPARISONS.map(c => ({ id: c.id, title: c.title.split("：")[0] })),
  papers: LIBRARY.length,
  topics: TOPICS.map(t => ({ id: t.id, title: t.title, branches: t.branches.map(b => b.title).slice(0, 4).join("、") + (t.branches.length > 4 ? "…" : "") })),
  // 每個面向的第一則
  trends: Object.keys(AREAS).map(a => TRENDS.find(t => t.area === a)).map(t => ({ id: t.id, title: t.title, area: AREAS[t.area][0] })),
  trendCount: TRENDS.length,
  updated: UPDATED,
};
