/* 術語百科的目錄：名稱、摘要和比較表的標題。用 `?computed` 引用（說明見 homeData.js），內文在 termText.js */
import { TERMS } from "./glossary.js";
import { COMPARISONS } from "./comparisons.js";

export default {
  terms: TERMS.map(({ id, name, abbr, cat, aliases, summary }) => ({ id, name, abbr, cat, aliases, summary })),
  comparisons: COMPARISONS.map(c => ({ id: c.id, title: c.title, intro: c.intro, rows: c.rows.map(({ term, name }) => ({ term, name })) })),
};
