# 模型計算圖檢視器

純前端（Svelte 5 + Vite，沒有後端）。輸入 Hugging Face 模型名稱，畫出 transformer 的計算圖、權重 tensor，以及預先跑好的實際 forward trace。

## 開發與部署

```bash
npm install
npm run dev            # 開發伺服器，http://localhost:5173
npm run build          # 輸出到 dist/（含 public/graphs/），可以放到任何靜態網站
npm run preview        # 預覽 dist/
npm run build:single   # 輸出 dist-single/index.html：JS、CSS 全部內嵌成一個檔案（graphs/ 要另外放在旁邊）
```

- `.github/workflows/pages.yml`：push 到 `main`、或 trace workflow 跑完後，自動 build 並部署到 GitHub Pages（Settings → Pages → Source 選 **GitHub Actions**）。
- 網址可以帶參數：`?model=Qwen/Qwen2.5-0.5B`（內建模型直接用內建資料開，不連網；其他模型才讀 Hugging Face；內建模型加 `&src=hf` 改讀 Hugging Face）。畫面設定也會寫進網址，整串貼給別人就是同一個畫面：`prec`（精度，例如 `int4`）、`tab`（`tensors` / `trace`；窄螢幕另有 `notes`）、`ctx`（context 長度）、`batch`、`kv=8`（FP8 KV cache）。換模型會留一筆瀏覽紀錄，上一頁回到前一個模型。
- 內建模型的資料（config 快照、預先算好的 trace）都在網站裡，不需要連網也不需要 token。輸入其他模型名稱時才會即時讀 Hugging Face；遇到 gated / 私人模型（401 / 403）時，頁面會出現授權說明，直接在那裡貼上 Read 權限的 token。token 只放在送往 huggingface.co 的請求裡；勾「記在這個瀏覽器」才會存進 localStorage。

## 選模型

內建 Qwen 2、2.5、3、3.5、3.6、3.8 的官方生成模型，包含 Base／Instruct／Thinking、Coder、Math、VL，以及 FP8／AWQ／GPTQ 版本。每份設定固定 Hugging Face commit；GGUF、MLX、音訊、embedding、reranker 與 reward 模型不在此清單內。

更新官方清單可執行 `node tools/import-qwen.mjs`（需要網路），再跑 `npm run check` 與 `npm run build`。`expect.from: header` 表示已用官方 checkpoint 檔頭核對；沒有 `expect` 的模型尚未逐一核對全部權重。新模型的實際 forward trace 由 GitHub Actions 產生。

- **直接輸入名稱**：例如 `Qwen/Qwen2.5-VL-7B-Instruct`（也可以貼整個 huggingface.co 網址），按 Enter 載入（在頁面任何地方按 `/` 可以跳到輸入框）。會讀 `config.json` 和 safetensors header。開始讀之前會先查 `main` 目前指向哪個 commit，之後全部固定讀那個 commit（頁面上會顯示 commit，可點到 Hugging Face 看那個版本）。只認 Transformers 標準檔名 `model.safetensors.index.json` / `model.safetensors`，根目錄和子資料夾都會找。同一個 repo 有好幾份（例如不同量化版本放在不同子資料夾）時，來源列會出現「權重版本」選單可以切換（網址會帶 `&dir=`）；子資料夾有自己的 `config.json` 時用它的。只有 GGUF 或其他檔名時，會說明 repo 裡有什麼、改用推算的數字。
- **選單**：點輸入框右邊的箭頭，或直接打關鍵字（不分大小寫、可以空格分詞，例如 `llama 3`、`qwen 2.5 7b`）；選了就直接載入。最上面是最近看過的 5 個模型（記在這個瀏覽器），目前的模型會標出來。清單依模型系列分組（上方按鈕可以只看某個系列，Qwen 各代合成一個，模型少的系列收在「更多」）、有 trace 的模型、Hugging Face 搜尋結果（`/api/models?search=`，依下載數排序）。選內建範例只用內建的 config 快照，不連網。
- 摘要標題旁的核對狀態（例如「和實際模型一致」）：計算圖是用 config + 架構模板推算的，這裡拿實際權重檔（safetensors header）或 trace 的參數量比對，確認沒畫錯；不一致時會直接展開說明。讀不到 Hugging Face 的權重檔時（連不到網路等），摘要上方會有黃色提示，展開「哪些資料受影響」可以看到哪些數字是推算的。

### dtype

dtype 來自 safetensors header。沒有 header 時，改用 config 的 `torch_dtype`（或 `dtype`、`text_config.torch_dtype`）推定，權重表裡標成斜體加 `*`；config 也沒寫時顯示 `—`。權重大小也依同一個 dtype 估算。

### 權重 Tensors

預設列出每一層。打開「合併結構相同的層」後，連續且結構相同的編號子模組（例如 `layers.1 … 27`）會併成一列。

## 重點整理與術語

- 右側欄（窄螢幕在計算圖下面）是目前模型的**重點整理**，分成兩個主題：**推論**（每 token 計算量、KV cache、context、MoE 啟用量、權重記憶體）和**訓練**（穩定性設計、router 負載平衡、全參數 / LoRA 的記憶體估算）。
- 摘要裡有**每層的 block 類型**（Sequence mixing、FFN、Vision encoder 各一條，一格一層；每層都一樣時不顯示），MoE 模型另有 **MoE 區塊**（Routing、Expert size、Shared expert、Router、Layers、Active per token）。
- 文字裡的**術語**（GQA、RoPE、Gated DeltaNet、QSA…）加了虛線底線：滑鼠移過去出現簡短說明和這個模型的數值，點一下從右邊打開完整說明，依序是：為什麼需要它（白話、從零講起）→ 圖解 → 公式和設計 → 優缺點 → 用途 → 這個模型的參數 → 補充、「在圖上看」。計算圖方塊旁的 `?` 也會打開同一個說明。
- **術語百科**只列成熟、常用或正熱門的術語，可以搜尋、只看目前模型用到的。術語頁下方列出用到這個技術的內建模型，百科首頁的「依技術找模型」可以直接選；名單由 config 和計算圖算出（`src/lib/termUsage.js`）。
- **論文庫**：整理和分類 arXiv 論文，不寫摘要，點論文直接到 arXiv。`src/lib/paperMap.js` 是分類（主題 → 分支 → 論文），心智圖和分類頁都照它畫；`src/lib/paperTags.js` 是跨主題的標籤（多半由分支和術語自動帶出）；`src/lib/papers.js` 是論文的一句話定位（`P(…)` 是重點論文，冷門或很新的用 `N(…)`），加上 `glossary.js` 引用過的其他論文。另有可以搜尋、篩選、匯出的清單。`src/lib/research.js` 的 `RESEARCH` 列出「研究中的方法」：仍寫在 `glossary.js`，只是不列在術語百科；普及之後從 `RESEARCH` 刪掉就會移回去。新增論文後跑 `node tools/paper-meta.mjs` 取得標題和作者，再放進 `paperMap.js` 的分支。
- **最新趨勢**（`src/lib/trends.js`）：依面向（模型動向、模型結構、推論與服務、訓練、Agent、評測與安全）分頁，每則用 `area` 指定面向，並寫為什麼發生、目前看到的、還不確定的，並附來源。更新內容時一起改 `UPDATED`。「內建模型」的統計由 config 現算。
- 術語表所有模型共用：`src/lib/glossary.js`。新增術語：在 `TERMS` 加一筆 `{id, name, abbr, cat, aliases, summary, what, formula, notes, applies(s), params(s, ctx), find, diagram}`；`aliases` 是文字裡要標出來的字，`diagram` 對應 `src/components/diagrams/` 裡的圖解（在 `Diagram.svelte` 註冊）。說明文字和公式可以用 LaTeX（`$...$`、`$$...$$`，由 KaTeX 排版，見 `src/lib/math.js`）。圖解裡的數學標籤用 `src/components/diagrams/Tex.svelte`。每個術語也要在 `src/lib/glossaryIntro.js` 寫 `plain`（為什麼需要它）和 `uses`（用途），在 `src/lib/tradeoffs.js` 寫優缺點；`npm run check` 會檢查有沒有缺，也會照 `tools/glossary-style.mjs` 的用詞表檢查大陸用語和簡體字。
- Qwen4 的說明與數據來自 Qwen3.8-Flash-Next 技術報告。

## 程式結構

```
src/
  App.svelte                 版面配置
  app.css                    顏色 token（含深色模式）與共用 class
  lib/
    app.svelte.js            全站狀態（runes）與動作：loadModel、loadPreset、focusGraph、openTerm
    presets.js               內建模型的清單；選到模型才下載它那個系列的 config
    modelFiles / modelList / modelConfigs.js  打包時讀 models/ 的模型檔，拆成清單和 config
    modelData.js             模型檔的分組與格式檢查
    model.js                 對外的入口（re-export archs/ 和 graph/）
    graph/ir.js              圖的 IR、參數量、預期 tensor、validateGraph
    graph/blocks.js          共用 block：attention、MLP、MoE、norm、layerStack…
    quant.js                 量化設定、量化 tensor 合併回邏輯權重、記憶體估算
    hf.js                    Hugging Face：config、safetensors header（HTTP Range）、搜尋
    tensors.js               權重樹、結構相同的層合併、dtype 推定
    summary.js               參數分布、架構細節表
    keypoints.js             重點整理、KV cache 計算
    glossary.js              共用術語表、文字中的術語比對
    glossaryIntro.js         術語的白話說明（為什麼需要它）和用途
    tradeoffs.js             術語的優缺點
    papers.js                論文庫：重點論文和全部論文
    research.js              還在研究階段的方法（列在論文庫，不列在術語百科）
    paperMap.js              論文的分類（主題 → 分支 → 論文）
    paperTags.js             論文的標籤（規則和個別指定）
    papersMeta.js            論文的標題、日期、作者（tools/paper-meta.mjs 產生）
    paperStore.js            網頁上用的論文資料和搜尋索引（由 paperRows.js 展開）
    trends.js                最新趨勢
    homeData / glossaryIndex / termText / termPapers / trendLinks / paperOverview / paperRows.js  用 `?computed` 引用，打包時算好（vite.config.js），頁面不用下載整份資料
    pages.svelte.js          每一頁打開時才下載
    graphSearch.js           在圖上找方塊
    trace.js                 trace JSON 的處理與 ELK 排版（ELK 第一次打開 Trace 分頁才載入）
  archs/                     架構模板（decoder、qwen4、gpt2、bert）與 vision/ 視覺編碼器
  components/
    ModelPicker / ModelList  模型輸入與選單
    Callout / DataNotice     提示區塊、資料缺漏提示
    SummaryCard（規模 + 維度 + 細節分頁）/ ParamBar / SpecSections / MoePanel / LayerStrip
    Tabs / Toggle
    GraphView / GraphNode    計算圖（GraphNode 遞迴）
    TensorTable / TensorTree / TensorRow
    TraceView
    NotesPanel / RichText / Term / TermPopover / TermDrawer / TermCard / GlossaryOverview / Formula
    diagrams/                術語圖解（SVG）
models/<org>/<name>.json     內建模型，一個模型一個檔案（見下面「模型資料」）
public/graphs/               trace 資料（tools/trace_model.py 產生）
```

## 資料來源

1. `config.json`：用來決定架構模板，推算每一步的 shape。
2. safetensors header：用 HTTP Range 只下載檔頭（KB 等級），列出實際的 tensor 名稱、shape、dtype，並和模板推算的參數量比對。
3. `public/graphs/*.json`（「實際計算圖」分頁）：事先用 Transformers 實際跑一次 forward 記錄下來的每個 torch 運算。

## 實際計算圖（trace）

`tools/trace_model.py` 只用 config 建立模型（不下載權重），跑一次 forward，記錄每個運算所在的模組、輸出 shape、輸入來源和用到的權重，存成 `public/graphs/<org>__<name>.json`，並更新 `public/graphs/index.json`。

- 純文字模型：在 meta device 上建立（tensor 只有 shape 沒有數值），輸入 B = 1、T = 12，70B 模型也只要幾秒。
- 多模態模型：模型要看 token 的實際數值才知道圖片要放在哪裡，所以改在 CPU 上真的跑一次。每個權重都是「一個 0 廣播成完整 shape」，不佔記憶體（176B 的模型也只用幾百 MB）。輸入是一段短文字加一張小圖：Qwen-VL 系列用 64×64 的圖（4 個影像 token），CLIP / SigLIP 用編碼器的固定解析度（LLaVA 576 個 token，Gemma 3 256 個）。Gemma 3 要跑約 1.5 分鐘。
- 不認得的多模態模型（例如需要特殊輸入的），會退回只 trace 語言模型，頁面上會註明。

網頁用 fetch 讀 `graphs/` 資料夾，所以要透過 http 開啟（`npm run dev` 或 `npm run preview`）。

### 用 GitHub Actions 產生

1. 在 `models/<org>/<name>.json` 設 `"trace": true`，push 到 `main`。只改到 `models/` 時，只會 trace 改到的模型；改了 `tools/` 或 workflow 會全部重跑。
   - trace 會記下 config 取自的 Hugging Face commit（trace JSON 的 `revision`，Trace 分頁和來源列會顯示）。模型檔有寫 `"revision"` 時固定 trace 那個 commit，否則用當下的 `main`。
2. `.github/workflows/trace.yml` 會安裝 CPU 版 torch 和 Transformers main 分支，追蹤所有模型，把 `public/graphs/` commit 回 repo，接著 `pages.yml` 會重新部署。
3. Gated 模型（meta-llama、mistralai、google/gemma）要先在 repo 的 Settings → Secrets 加上 `HF_TOKEN`，並在 Hugging Face 上同意該模型的授權。
4. 也可以在 Actions 頁面手動執行，填入要追蹤的模型名稱。


### 在本機產生

```bash
pip install torch transformers
python tools/trace_model.py Qwen/Qwen2.5-0.5B
python tools/trace_model.py $(node tools/models.mjs --trace)   # models/ 裡所有 trace: true 的模型
python tools/trace_model.py --config my_config.json --name my-org/my-model   # 不連網
python tools/trace_model.py --config models/Qwen/Qwen3-0.6B.json            # 直接用模型檔
```

### 限制

- shape 是上面那組輸入時的值；只畫和輸出有關的運算。
- 預設隱藏只改 shape 的運算（view、transpose…）和不依賴輸入內容的輔助計算（RoPE 角度、mask），可以在頁面上打開。
- meta tensor 沒有數值，所以會讀數值的檢查（例如 packed sequence 偵測）被換成「不是」；attention 用 eager 實作，MoE 用 batched_mm 實作，畫出來的是數學上的計算，不是實際跑的 kernel。
- 只支援 Transformers 內建的架構（不執行 `trust_remote_code`）。

## 支援的架構模板

- 量化版本（AWQ、GPTQ、FP8…）沿用原架構的模板
- Decoder：Llama、Mistral、Mixtral（MoE）、Qwen2 / Qwen2-MoE、Qwen3 / Qwen3-MoE（QK-Norm）、Gemma / Gemma 2（sandwich norm、soft-cap）、Phi-3（合併 QKV），以及其他 Llama-like 模型（通用模板，會顯示警告）
- Qwen4 / Qwen4-MoE / Qwen3.8-Flash-Next（`qwen4`、`qwen4_moe`、`qwen4_exp`）：Gated Residual（4 條 residual stream）、Gated DeltaNet + Qwen Sparse Attention 交錯、N-gram Embedding (PLE)、MoE + shared expert。依照 Transformers 的 `modeling_qwen4*.py` 實作
- GPT-2
- BERT / RoBERTa
- 多模態（視覺 + 語言）：Qwen2-VL、Qwen2.5-VL（window attention）、Qwen3-VL（DeepStack）、Qwen4 的視覺編碼器；LLaVA（CLIP + 2 層 MLP projector）；Gemma 3（SigLIP + avg pool projector）。圖上分成「文字」和「圖片」兩條分支，在 `<image>` token 的位置合併

不支援的架構會用通用 decoder 模板畫，權重分頁仍然顯示實際 tensor。

## 新增架構

給人和 AI agent 的完整步驟：[`.claude/skills/add-model-architecture/SKILL.md`](.claude/skills/add-model-architecture/SKILL.md)（`AGENTS.md` / `CLAUDE.md` 會指向它）。簡單來說：

- Llama 類 decoder 只差一點點：在 `src/archs/decoder.js` 的 `VARIANTS` 加一行。
- 結構不同：新增 `src/archs/<name>.js`（`spec` + `build`，選填 `kv`、`keyPoints`、`sections`、`dims`），加到 `src/archs/index.js` 的 `ARCHS`。
- 新的視覺編碼器：`src/archs/vision/`，加到 `ENCODERS`。
- 圖用 `src/lib/graph/ir.js` 的四種節點（`op` `grp` `res` `par`）和 `src/lib/graph/blocks.js` 的共用 block 組成；每層種類不同時用 `layerStack` 自動合併週期。
- 驗證：

```bash
npm run check                                   # 所有內建範例：建圖、IR 檢查、和 trace 比參數量與 shape
npm run check -- --config cfg.json --header hdr.json   # 新模型的 config 和 safetensors header
npm run check -- --hf org/name                  # 直接讀 Hugging Face
```

## 量化

讀 `config.json` 的 `quantization_config`（GPTQ、AWQ、bitsandbytes 4/8-bit、FP8、compressed-tensors、MXFP4），程式在 `src/lib/quant.js`：

- 摘要顯示量化方式、平均 bits / 權重；「架構細節」多一個「量化」區塊。
- 「權重 Tensors」把 `qweight` / `scales` / `qzeros`、`weight_scale_inv`、`absmax` 等合併回原本的權重，shape 是還原後的維度、大小含 scale；可以切換「顯示實際存的 tensor」。
- 計算圖上被量化的 Linear 權重標 `INT4` / `FP8` 等。
- 「參數與記憶體」（收合）估算不同量化方式的權重大小，和 BF16 / FP8 的 KV cache。摘要上方的「執行約需」是同一個估算的合計（預設 32K context、batch 1），點它會打開這一頁調整設定。
- trace 用未量化的結構（`trace_model.py` 會移除 `quantization_config`）。

摘要最上面顯示的是**維度**（hidden、層數、heads × head_dim、FFN / MoE、vocab、context）；參數量只放在下面的小字和收合區塊。

## 模型資料

每個內建模型是一個檔案 `models/<org>/<name>.json`（格式定義在 `src/lib/modelData.js`）：

```json
{
  "id": "Qwen/Qwen3-0.6B",
  "family": "qwen3",
  "order": 20,
  "trace": true,
  "note": "（選填）config 裡哪些數值是推測的",
  "sources": ["https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json"],
  "expect": { "params": 596049920, "from": "trace" },
  "config": { "model_type": "qwen3", "...": "config.json 的快照" }
}
```

- `id` 必須和路徑一致；`family` 是模型系列（`src/lib/modelData.js` 的 `FAMILIES`，新系列先加進去），選單依系列分組，`order` 決定系列內順序；選單上的「文字 / 圖片 / 影片 / 聲音」從 config 判斷（`vision_config`、video / audio token、`audio_config`），判斷不對時可以用 `modalities` 覆寫。
- `trace: true` 的模型會由 GitHub Actions 產生 trace；Hub 上沒有 config（還沒公開、gated）時，`trace_model.py` 會改用這個檔案的 `config`。
- `expect.params` 是回歸檢查的基準：`npm run check` 會比對模板算出來的參數量。`from` 註明數字來源（`trace` / `header` / `official` / `template`）。
- `note` 會在用內建 config 時顯示在頁面上；從 Hugging Face 讀到真正的 config 時不顯示。
- 新增模型只要新增一個檔案，不會和別人改到同一個檔案。

## 內建範例的數值

從選單選內建範例時只用內建的 config；直接輸入名稱時會先讀 Hugging Face，連不到才改用內建的 config。Qwen4-35B-A3B 和 Qwen3.8-Flash-Next 的範例 config 混用了官方公開數值、技術報告和 Transformers 預設值（頁面上會列出哪些是推測的）。部署後輸入模型名稱會讀取真正的 config.json，以那個為準。
