# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

兩群使用者並重，同一個頁面同時服務兩邊：

- **工程師**：ML／推論工程師。快速查某個模型的結構、每個權重的大小、KV cache、不同精度下要幾 GB 記憶體，或比較不同架構。他們看的是數字。
- **學習者**：想搞懂 transformer 的學生或轉職者。邊看計算圖邊讀術語說明，從零理解每個設計為什麼存在。他們看的是說明。

## Product Purpose

輸入任何 Hugging Face 模型名稱（或從內建清單選），畫出 transformer 的計算圖、列出權重 tensor，並附上預先跑好的實際 forward trace、記憶體估算和中文術語說明。成功的標準是：工程師幾秒內拿到需要的數字，學習者看完圖和說明就懂這個模型的設計。

## Positioning

- **任何 HF 模型都能看**：只要有 `config.json` 和對應的架構模板就能畫出計算圖，不用下載權重。
- **中文術語說明**：每個術語都有白話說明、圖解、公式和優缺點，數字直接套用目前這個模型。
- **記憶體估算**：權重、KV cache 和不同精度下需要多少記憶體，放不放得進某張顯示卡。

## Operating Context

- 部署在 GitHub Pages（`.github/workflows/pages.yml`）。網址可以帶參數，例如 `?model=Qwen/Qwen2.5-0.5B`。
- 內建模型的 config 快照和 trace 都打包在網站裡，不連網也能看。輸入其他模型時才即時讀 Hugging Face（config、safetensors header、搜尋 API）。
- gated／私人模型要使用者貼自己的 Hugging Face Read token，token 只送往 huggingface.co。
- Trace 由 GitHub Actions（`.github/workflows/trace.yml`）用 Transformers 實際跑 forward 產生，輸出在 `public/graphs/`。

## Capabilities and Constraints

- 三個主要視圖：計算圖（由 config 加架構模板推算）、權重 tensor（實際 header 或推算）、實際 trace（只有部分內建模型有）。
- **核對**：推算出的圖會拿實際權重檔 header 或 trace 的參數量和權重名稱比對，確認沒畫錯。這是功能，不是主打的差異點。
- 精度切換（BF16、FP8、INT8、INT4、NF4）會改變權重大小和記憶體估算。
- 純前端（Svelte 5 + Vite），沒有後端。
- 公開開源，任何人都能用，不需要登入。
- 手機上也要能正常操作，不只是能顯示。
- 架構模板在 `src/archs/`，模型資料是 `models/<org>/<name>.json`，一個模型一個檔案。

## Brand Commitments

- 名稱：模型計算圖檢視器（repo 名稱 ModelAtlas）。
- 介面文字一律用繁體中文、台灣用語。術語文字的用詞由 `tools/glossary-style.mjs` 檢查（`npm run check`）。
- 介面不要有「AI 生成」的感覺：操作提示不寫在畫面上，說明留在術語卡裡。

## Evidence on Hand

- 內建模型資料：`models/` 底下 300 多個模型檔，涵蓋 Qwen、Llama、Gemma、DeepSeek、LFM 等系列。
- 預先跑好的 trace：`public/graphs/`。
- 術語表：`src/lib/glossary.js`、`src/lib/glossaryIntro.js`、`src/lib/tradeoffs.js`。
- 沒有使用者見證、使用數據或媒體報導，不要自行編造。

## Product Principles

1. **數字和說明各有位置**：工程師要的數字永遠在第一眼看得到；給學習者的說明放在術語卡，需要時才打開。
2. **推算要誠實**：推算的數字標明是推算，能和實際檔案核對的就核對，不一致時直接說。
3. **任何模型都能看**：功能不能只對內建模型有效，輸入任意 HF 名稱也要盡量給出結果。
4. **不連網也能用**：內建模型的體驗不依賴外部服務。
