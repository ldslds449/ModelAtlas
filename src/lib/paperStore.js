/* 網頁上用的論文資料：把 paperRows.js 展開成物件，並建立查詢用的索引。論文庫首頁畫好之後才下載 */
import data from "./paperRows.js?computed";
import overview from "./paperOverview.js?computed";
import { paperUrl } from "./research.js";

const TOPICS = overview.topics, TAGS = overview.tagGroups.flatMap(g => g.tags);
/** 全部論文，新的在前。key：重點論文；refs：有關的術語；tags：標籤 */
const LIBRARY = data.rows.map(([id, title, name, one, date, author, authors, key, t, b, refs, tags]) => ({ id, title, name: name || title.split(":")[0], one, date, author, authors, key: !!key,
  topic: TOPICS[t].id, branch: TOPICS[t].branches[b].title, refs: refs.map(i => data.terms[i][0]), tags: tags.map(i => TAGS[i].id) }));
const LIB_BY_ID = new Map(LIBRARY.map(p => [p.id, p]));
const TERM = new Map(data.terms.map(([id, name, abbr, short]) => [id, { id, name, abbr, short }]));

const byBranch = new Map();
for (const p of LIBRARY.toReversed()) { const k = p.topic + "/" + p.branch; if (!byBranch.has(k)) byBranch.set(k, []); byBranch.get(k).push(p); }
/** 一個分支的論文，舊的在前 */
const papersIn = (t, b) => byBranch.get(t.id + "/" + b.title) ?? [];
/** 提出某個研究中方法的論文，舊的在前 */
const papersOf = id => (data.methods[id] ?? []).map(p => LIB_BY_ID.get(p)).filter(Boolean);

/* 搜尋用的文字：[名稱和標題, 其他] */
const low = l => l.filter(Boolean).join(" \n").toLowerCase();
const titleOf = new Map(TOPICS.map(t => [t.id, t.title])), tagOf = new Map(TAGS.map(t => [t.id, t]));
const INDEX = new Map(LIBRARY.map(p => [p.id, [
  low([p.name, p.title, p.id]),
  low([p.author, p.date, p.one, titleOf.get(p.topic), p.branch, ...p.refs.flatMap(t => [TERM.get(t).name, TERM.get(t).abbr]), ...p.tags.flatMap(t => [tagOf.get(t).name, tagOf.get(t).also])]),
]]));

/** 一筆 BibTeX（作者只有第一位，其他寫 others） */
function bibtex(p) {
  const word = s => (s || "").normalize("NFKD").replace(/[^A-Za-z0-9]/g, "").toLowerCase();
  const first = p.title.split(/[\s:–-]+/).map(word).find(w => w && !/^(a|an|the|on|of|in|to|for|towards?)$/.test(w)) || "";
  return `@misc{${word(p.author.split(" ").at(-1))}${p.date.slice(0, 4)}${first},
  title         = {${p.title}},
  author        = {${p.author}${p.authors > 1 ? " and others" : ""}},
  year          = {${p.date.slice(0, 4)}},
  eprint        = {${p.id}},
  archivePrefix = {arXiv},
  url           = {${paperUrl(p.id)}}
}`;
}

export default { LIBRARY, LIB_BY_ID, TERM, INDEX, papersIn, papersOf, bibtex };
