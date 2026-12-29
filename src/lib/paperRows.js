/*
 * 全部論文，壓成陣列讓檔案小一點。用 `?computed` 引用（說明見 homeData.js），由 paperStore.js 展開。
 * 主題、分支、標籤和術語用編號，順序和 paperOverview.js、這裡的 terms 一樣。
 */
import { LIBRARY, TOPICS, TERM_BY_ID, METHODS, papersOf } from "./papers.js";
import { TAGS } from "./paperTags.js";
import { shortName } from "./glossaryNav.js";

const terms = [...new Set(LIBRARY.flatMap(p => p.refs))];
const at = new Map(terms.map((id, i) => [id, i])), tagAt = new Map(TAGS.map((t, i) => [t.id, i]));
const topicAt = new Map(TOPICS.map((t, i) => [t.id, i]));
export default {
  /** [術語 id, 名稱, 縮寫, 短名稱] */
  terms: terms.map(id => { const t = TERM_BY_ID.get(id); return [id, t.name, t.abbr ?? "", shortName(t)]; }),
  /** 研究中的方法 → 提出它的論文，舊的在前 */
  methods: Object.fromEntries(METHODS.map(t => [t.id, papersOf(t).map(p => p.id)])),
  /** [id, 標題, 短名稱（和標題冒號前相同時是 0）, 一句話, 日期, 第一作者, 作者數, 重點, 主題, 分支, 術語, 標籤] */
  rows: LIBRARY.map(p => { const t = topicAt.get(p.topic); return [p.id, p.title, p.name === p.title.split(":")[0] ? 0 : p.name, p.one, p.date, p.author, p.authors, +p.key,
    t, TOPICS[t].branches.findIndex(b => b.title === p.branch), p.refs.map(r => at.get(r)), p.tags.map(x => tagAt.get(x))]; }),
};
