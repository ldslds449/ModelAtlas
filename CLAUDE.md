# 給 AI agent 的說明

純前端的 transformer 計算圖檢視器（Svelte 5 + Vite）。介面文字用繁體中文。

- **新增 / 修正模型架構**：照 [`.claude/skills/add-model-architecture/SKILL.md`](.claude/skills/add-model-architecture/SKILL.md) 做。
- 內建模型資料：`models/<org>/<name>.json`，一個模型一個檔案（格式見 `src/lib/modelData.js`）。
- 架構模板在 `src/archs/`，通用的圖元件在 `src/lib/graph/`，量化在 `src/lib/quant.js`，術語在 `src/lib/glossary.js`（白話說明和用途在 `src/lib/glossaryIntro.js`、優缺點在 `src/lib/tradeoffs.js`，寫法見 SKILL 第 5 節）。
- 論文庫在 `src/lib/papers.js`、分類在 `src/lib/paperMap.js`、標籤在 `src/lib/paperTags.js`（只收錄和分類，不寫摘要；加論文後跑 `node tools/paper-meta.mjs`，再放進一個分支；`papersMeta.js` 不要手改），最新趨勢在 `src/lib/trends.js`（更新時改 `UPDATED`，每則要用 `area` 指定面向，也都要有來源）。
- 術語百科只放成熟、常用或熱門的術語；只有單篇論文、還沒普及的方法，把 id 加進 `research.js` 的 `RESEARCH`，會改列在論文庫。
- 改完一定要跑：`npm run check`（架構驗證）和 `npm run build`。
- `public/graphs/` 是 `tools/trace_model.py` 產生的，不要手改。
