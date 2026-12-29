/*
 * 論文庫首頁（全部主題的心智圖）要用的資料：主題、分支、篇數、標籤和趨勢的標題。
 * 用 `?computed` 引用（說明見 homeData.js）；論文本身在 paperStore.js，之後才下載。
 */
import { LIBRARY, TOPICS } from "./papers.js";
import { TAG_GROUPS } from "./paperTags.js";
import { TRENDS } from "./trends.js";

const tags = {};
for (const p of LIBRARY) for (const t of p.tags) tags[t] = (tags[t] || 0) + 1;
export default {
  total: LIBRARY.length,
  topics: TOPICS.map(t => ({ id: t.id, title: t.title, color: t.color, sum: t.sum, branches: t.branches.map(b => ({ title: b.title, desc: b.desc, n: b.ids.length })) })),
  tagGroups: TAG_GROUPS.map(g => ({ title: g.title, tags: g.tags.map(({ id, name, also }) => ({ id, name, also })) })),
  /** 每個標籤有幾篇 */
  tagCount: tags,
  trends: TRENDS.map(({ id, title, terms, papers }) => ({ id, title, terms, papers })),
};
