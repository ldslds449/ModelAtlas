---
name: 模型計算圖檢視器
description: Transformer 模型的工具書：計算圖、權重、記憶體與術語，一頁查完
colors:
  paper: "#f6f5f1"
  sheet: "#fffefb"
  ink: "#1f1d1a"
  ink-press: "#26231f"
  graphite: "#625e57"
  hairline: "#e0dcd3"
  rule: "#8f897e"
  embedding-blue: "#2f5bd3"
  embedding-blue-wash: "#e6ecfb"
  attention-violet: "#7a4cc2"
  attention-violet-wash: "#f1eafb"
  attention-violet-2: "#a483e0"
  attention-violet-3: "#c9b3f0"
  mlp-amber: "#b0670b"
  mlp-amber-wash: "#fcf1e1"
  mlp-amber-2: "#dca259"
  norm-teal: "#147a6e"
  norm-teal-wash: "#e2f4f1"
  rope-rose: "#b23a6a"
  rope-rose-wash: "#fbe8f0"
  shape-slate: "#716c64"
  shape-slate-wash: "#efede8"
  ok-green: "#1f7a3d"
  warn-ochre: "#9a5b00"
  warn-ochre-wash: "#fff4dc"
  err-red: "#b42318"
  err-red-wash: "#fde8e6"
  night-paper: "#151412"
  night-sheet: "#1c1b18"
  night-ink: "#ebe7e0"
  night-graphite: "#a49e94"
  night-hairline: "#302d28"
typography:
  title:
    fontFamily: "JetBrains Mono, ui-monospace, Menlo, Consolas, monospace"
    fontSize: "1.125rem"
    fontWeight: 500
    lineHeight: 1.3
  figure:
    fontFamily: "JetBrains Mono, ui-monospace, Menlo, Consolas, monospace"
    fontSize: "1.375rem"
    fontWeight: 500
    lineHeight: 1.2
    fontFeature: "tnum"
  figure-sm:
    fontFamily: "JetBrains Mono, ui-monospace, Menlo, Consolas, monospace"
    fontSize: "1rem"
    fontWeight: 500
    lineHeight: 1.4
    fontFeature: "tnum"
  headline:
    fontFamily: "IBM Plex Sans, IBM Plex Sans TC, system-ui, sans-serif"
    fontSize: "1rem"
    fontWeight: 600
    lineHeight: 1.4
  body:
    fontFamily: "IBM Plex Sans, IBM Plex Sans TC, system-ui, sans-serif"
    fontSize: "14px"
    fontWeight: 400
    lineHeight: 1.5
  reading:
    fontFamily: "IBM Plex Sans, IBM Plex Sans TC, system-ui, sans-serif"
    fontSize: "0.86rem"
    fontWeight: 400
    lineHeight: 1.75
  label:
    fontFamily: "IBM Plex Sans, IBM Plex Sans TC, system-ui, sans-serif"
    fontSize: "0.8rem"
    fontWeight: 400
    lineHeight: 1.4
  code:
    fontFamily: "JetBrains Mono, ui-monospace, Menlo, Consolas, monospace"
    fontSize: "0.8rem"
    fontWeight: 400
    lineHeight: 1.5
rounded:
  xs: "2px"
  sm: "4px"
  md: "6px"
  lg: "8px"
  pill: "999px"
spacing:
  xs: "4px"
  sm: "8px"
  md: "12px"
  lg: "16px"
  xl: "20px"
  2xl: "24px"
  3xl: "32px"
components:
  button:
    backgroundColor: "{colors.sheet}"
    textColor: "{colors.ink}"
    rounded: "{rounded.md}"
    padding: "6px 12px"
  button-sm:
    backgroundColor: "{colors.sheet}"
    textColor: "{colors.ink}"
    rounded: "{rounded.md}"
    padding: "4px 10px"
  button-ghost:
    backgroundColor: "transparent"
    textColor: "{colors.graphite}"
    rounded: "{rounded.md}"
    padding: "6px 12px"
  segment:
    backgroundColor: "{colors.sheet}"
    textColor: "{colors.graphite}"
    rounded: "{rounded.md}"
    padding: "4px 10px"
  segment-selected:
    backgroundColor: "{colors.ink-press}"
    textColor: "{colors.sheet}"
    rounded: "{rounded.md}"
    padding: "4px 10px"
  input:
    backgroundColor: "{colors.sheet}"
    textColor: "{colors.ink}"
    rounded: "{rounded.md}"
    padding: "6px 10px"
  chip:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.ink}"
    typography: "{typography.code}"
    rounded: "{rounded.sm}"
    padding: "2px 8px"
  keycap:
    backgroundColor: "{colors.sheet}"
    textColor: "{colors.graphite}"
    rounded: "{rounded.sm}"
    padding: "2px 5px"
  panel:
    backgroundColor: "{colors.sheet}"
    textColor: "{colors.ink}"
    rounded: "{rounded.lg}"
    padding: "16px 20px"
  graph-node:
    backgroundColor: "{colors.sheet}"
    textColor: "{colors.ink}"
    rounded: "{rounded.md}"
    padding: "6px 10px 6px 14px"
    width: "236px"
---

# Design System: 模型計算圖檢視器

## Overview

**Creative North Star: "工具書"**

這個介面是一本排版講究的參考書，不是儀表板，也不是行銷頁。工程師翻開它是為了查一個數字，學習者翻開它是為了讀懂一個設計，兩者在同一頁各有位置：數字永遠在第一眼的地方，用等寬字排得整整齊齊；說明收在術語卡裡，要讀時才打開，打開後給足行距。

氣質是**精確、帶點溫度**。精確來自細線、等寬數字和克制的外框；溫度來自微暖的紙色和墨色、讀說明時的寬鬆行距、白話的文案和不咄咄逼人的狀態提示。外框（頁首、按鈕、分頁、卡片）一律安靜、中性，顏色只交給內容：計算圖的方塊、層條、參數分布條。介面上不寫操作教學，控制項自己要看得懂，補充說明放進滑鼠提示。

密度中等偏高。頁面是應用程式的比例：內容寬度上限 1560px，計算圖佔主欄，重點整理佔 380px 側欄。

**Key Characteristics:**
- 墨色當主色，選中狀態整塊變墨色，像按下的開關
- 分類色只出現在計算圖、層條和資料圖上，外框不用
- 數字一律等寬字加 tabular-nums
- 扁平：深度靠底色層次和細線，不靠陰影
- 三級圓角（4／6／8px），加上給小色塊的 2px；藥丸形只有開關軌道
- 繁體中文介面，短標籤不加句號，不用驚嘆號

## Colors

一組微暖的中性色當紙和墨（像米白紙上的深褐墨，但仍然讀作灰），加上一組只屬於計算圖的分類色。

### Primary
- **按下的墨色**（ink-press）：主色。分段切換、精度選擇、展開模式的選中狀態整塊填滿這個顏色，文字反白。也用於焦點框和選中分頁的底線。深色模式反過來變成淺墨（night-ink）配深色字。

### Tertiary（分類色，只給內容用）
每個顏色對應計算圖上一種 block，配一個很淡的底色（wash）。方塊左側 5px 的色條、邊框、底色都來自同一組。
- **Embedding 藍**（embedding-blue）：Embedding、Linear、LM Head、矩陣乘法；記憶體條上的「Weights」
- **Attention 紫**（attention-violet）：Attention、Softmax、路由；記憶體條上的「KV cache」
- **MLP 琥珀**（mlp-amber）：MLP、MoE；核對狀態「部分一致」的圓點
- **Norm 青綠**（norm-teal）：Normalization；記憶體條上的「Linear attention state」
- **RoPE 玫瑰**（rope-rose）：位置編碼
- **形狀暖灰**（shape-slate）：逐元素運算、形狀變換、多模態類別

**同色相的深淺**（`--attn-2`、`--attn-3`、`--mlp-2`）只用在摘要卡的「每層結構」色條和 MoE 示意：同一列裡的層類型不換色相，用深淺區分，越接近底色代表看的範圍越小或越便宜：淺色模式是越淺，深色模式是越深（所以兩種模式的深淺順序相反，這是刻意的）。
- attention-violet：全域 attention · attention-violet-2：sliding／chunked／window attention、4:1 壓縮 · attention-violet-3：線性 attention（Gated DeltaNet）、短卷積、Mamba、128:1 壓縮
- mlp-amber：MoE（被選中的 expert）· mlp-amber-2：dense FFN、shared expert
- 青綠和玫瑰不出現在色條上，避免和計算圖圖例的 Normalization、位置編碼混淆。

### Neutral
- **紙**（paper）：頁面底色，也是面板內次一層的底（表頭、計算機區塊、選單 hover）
- **頁**（sheet）：面板、卡片、輸入框、按鈕的底色
- **墨**（ink）：主要文字、數字
- **石墨**（graphite）：次要文字、標籤、未選中的控制項
- **細線**（hairline）：所有邊框和分隔線
- **尺規線**（rule）：計算圖的連線、hover 時的邊框、虛線的輸入輸出方塊
- 語意色：成功綠（ok-green）只用於核對一致的圓點；警示赭（warn-ochre）和錯誤紅（err-red）用於提示區塊和不一致的狀態

深色模式用同一套角色換值（night-paper、night-sheet、night-ink、night-graphite、night-hairline），分類色調亮、wash 調暗。

### Named Rules
**暖而不黃原則。** 中性色只帶一點暖（色相約 40°、彩度很低），頁面整體仍要讀作灰白。底色看起來像米黃或咖啡色就是過頭了。

**分類色不上外框原則。** 藍、紫、琥珀、青綠、玫瑰只能出現在計算圖、層條、參數分布條、記憶體條和術語總覽的類別色塊上。按鈕、分頁、標題、連結一律用墨色和石墨。

**選中就是墨色原則。** 任何「目前選的是這個」的狀態都用墨色填滿或墨色底線表示，不用藍色、不用淡色底加彩色字。

## Typography

**Body Font:** IBM Plex Sans 和 IBM Plex Sans TC（後備 system-ui）
**Label/Mono Font:** JetBrains Mono（後備 ui-monospace、Menlo）

**Character:** 無襯線字負責閱讀和標籤，等寬字負責所有「可以拿來算的東西」：模型名稱、維度、參數量、tensor 形狀、commit。兩者並排時，一眼就分得出哪些是說明、哪些是規格。

字型從 Google Fonts 載入（`index.html`，`display=swap`）。不連網時退回系統字（macOS 上是蘋方和 Menlo），版面不受影響。

### Hierarchy
字級只用 `src/app.css` 的角色 token，不寫零散的 rem 值：`--fs-meta` .72rem（標籤、鍵帽、圖例）、`--fs-label` .8rem（欄位名稱、註記、小按鈕）、`--fs-ui` .86rem（清單、輸入框、閱讀段落）、`--fs-body` 1rem（標題、分頁）、`--fs-title` 1.125rem、`--fs-stat` 1.375rem、`--fs-display` 1.5rem。計算圖方塊和 Trace SVG 的字級跟著排版尺寸走，不在此列；術語卡圖解的 SVG 文字用 `--fs-meta`，次要註記固定 9 個單位（圖是照這兩個大小手動排的）。

- **Title**（500，1.125rem，等寬）：摘要卡上的模型名稱
- **Figure**（500，1.375rem，等寬，tabular-nums）：規模數字，例如參數量和權重大小
- **Figure small**（500，1rem，等寬，tabular-nums）：維度數字，例如 hidden、層數
- **Headline**（600，1rem）：頁面標題「模型計算圖檢視器」，只有這一處用 600
- **Body**（400，14px，行高 1.5）：介面文字的基準
- **Reading**（400，0.86rem，行高 1.75）：術語卡裡的白話說明，限 72ch 左右
- 術語卡的段落（做法、優缺點、用在哪裡、補充）用細線分開，段落標題是 `--fs-label` 灰色標籤，不和內文同一個樣子；優點、缺點各帶一條 2px 的淡綠、淡紅左邊線
- **Section heading**（500，1rem，下方 1px 細線）：側欄和架構細節裡的 h3，例如「推論」「訓練」
- **Subheading**（500，0.86rem，墨色）：h4，例如「記憶體」「優點」；和內文同大小，靠字重區分。小標題不小於內文。側欄的子分類前面加 6px 墨色小方塊，底下的內容內縮 14px、字色略淡
- **Label**（400 或 500，0.72 或 0.8rem）：數字上方的標籤、分組名稱、圖例。句首大寫，不加字距，不全大寫
- **Code**（400，0.8rem，等寬）：tensor 名稱、形狀、chip

### Named Rules
**資料標籤用英文原則。** 架構細節、維度、MoE、參數分布、記憶體估算、每層結構這類資料表的欄位名稱一律用英文、句首大寫（Layers、Routing、Vision encoder）；config 欄位名稱（model_type、head_dim）保持原樣。值和說明句仍用中文。

**能算的用等寬原則。** 數字、形狀、名稱、commit 一律用等寬字加 tabular-nums，同一畫面的數字格式要一致。

**層級靠大小和顏色原則。** 字重只用 400 和 500；600 只留給頁面標題和行內 `<b>`（全域上限 600）。不用 700 以上，不用斜體強調。

## Layout

- 外層容器最大寬度 1560px（1180px 以下是 1200px），左右留 16px（或 safe-area），上 20px、下 48px。
- 1180px 以上分兩欄：主欄放分頁和計算圖，右側 380px 放「這個模型的重點」，側欄 sticky、自己捲動。
- 1180px 以下變單欄，順序是摘要卡、計算圖、重點整理。
- 頁首是一行：標題、模型輸入框（最寬 640px）、術語總覽按鈕；560px 以下輸入框換到第二行佔滿寬度。
- 摘要卡的細節區（每層結構、參數與記憶體、架構細節）一律預設收起（混合架構也一樣，維度列已經寫出 DeltaNet／Attention），讓計算圖留在第一屏。換分頁時，分頁列如果在畫面下半部，就捲到最上面（減少動態時直接跳過去），新分頁的內容才有整個畫面。使用者打開的細節只屬於當下那個模型：換模型就回到預設，重新整理同一個模型時還原（sessionStorage）。細節列是一排展開開關，不是分頁：chevron 在前（收起時朝右、打開時朝下），打開的那個用墨色加 500 字重，不畫底線，和下面計算圖／權重／Trace 的分頁（墨色底線）區分。
- 記憶體計算機：單張 80 GB 放不下時，在顯示卡列下面寫出下一步：大約要幾張 80 GB（2 的次方張），以及換成哪個精度單張就放得下（點了直接切換精度）。
- 計算圖上方只有一列工具：圖內搜尋，右側是「圖例」按鈕（一排小色塊加文字）和縮放。圖例預設收起，打開後在工具列下方列出完整的顏色對照；打開與否記在這個瀏覽器。
- 560px 以下摘要卡內距縮成 12×16，規模的數字排成三欄（MoE 模型有四個時排成 2×2）、字級降到 `--fs-title`；細節分頁排成一列，放不下時左右滑。第一行的模型類別名稱（例如 Qwen3_5MoeForConditionalGeneration）不顯示，架構細節裡有；維度只列前 4 項，其他收在「其他 N 項」後面。
- 寬度不到 1180px（側欄放不下）時，「這個模型的重點」不排在計算圖後面，改成分頁列上的「重點」分頁（計算圖之後、權重之前）；網址 `tab=notes`。
- 計算圖比畫布寬時，畫布右緣用 32px 的紙色淡出提示往右還有內容，捲到最右邊就拿掉。
- 摘要卡的規模和維度是左右兩欄（grid）；維度多的時候在自己那欄換行，兩欄之間的細線不會掉到下一列。
- 間距在 4px 格線上：4、8、12、16、20、24、32。群組內用 4–8，群組之間用 12–16，面板內距 16×20。
- 其他斷點：700px（摘要卡的維度改成上下排）、760px（記憶體計算機改成左右兩欄）。
- 觸控裝置（`pointer:coarse`）：版面密度不變，只放大點擊範圍。按鈕、輸入框、分段控制至少約 40px 高，chip 36px；行內的術語連結和計算圖上的「?」用看不見的延伸區域放大可點範圍，字不變大。觸控裝置不顯示 `/` 鍵帽。

## Elevation & Depth

系統是扁平的。深度靠兩層底色（紙和頁）加 1px 細線表達：頁面是紙，面板是頁，面板裡次一層的區塊再回到紙色。陰影只出現在真正浮在頁面上的東西。

### Shadow Vocabulary
- **浮層**（`box-shadow: 0 1px 2px #0000001a, 0 12px 32px #00000026`）：模型選單的下拉面板
- **對話框**（`box-shadow: 0 1px 2px #0000001a, 0 24px 48px #00000033`）：術語總覽
- **側拉**（`box-shadow: -8px 0 30px #0002`）：右側術語抽屜
- **術語 popover**（`box-shadow: 0 6px 24px #0002`）

### Named Rules
**平放原則。** 面板、卡片、按鈕在靜止時沒有陰影。只有浮在頁面上的選單、對話框、抽屜、popover 有陰影。

## Shapes

三級圓角，依元件大小決定：
- **2px**（xs，`--r-xs`）：只給 8–10px 的圖例色塊和 focus 外框；小方塊用 4px 會看起來像圓點
- **4px**（sm）：chip、keycap、標籤、選單裡的系列按鈕
- **6px**（md）：按鈕、輸入框、分段切換、計算圖方塊、提示訊息
- **8px**（lg）：面板、卡片、畫布、下拉選單、對話框

邊框一律 1px 細線；計算圖方塊和群組框用 1.5px 的分類色。藥丸形（`--r-pill`）只用在開關（Toggle）的軌道；顯示選項（權重表的「合併結構相同的層」、Trace 的「隱藏形狀運算」等）一律用 Toggle，不用原生 checkbox。只有表單裡的「記在這個瀏覽器」這類設定保留 checkbox。其他只有圓點（狀態點、residual 的加號）是正圓。

## Components

### Buttons
像儀器上的開關：扁平、細邊框、小圓角，按下就變墨色。
- **Shape:** 6px
- **Default:** 頁色底、1px 細線、墨色字，內距 6×12（小尺寸 4×10）
- **Hover:** 邊框變成尺規線色
- **Focus:** 2px 墨色焦點框，外推 2px
- **Ghost:** 透明底、石墨色字，hover 時底色變紙色、字變墨色
- 頁面上沒有彩色的主要按鈕；「主要動作」靠位置和文字，不靠顏色

### Segmented Control（標誌元件）
精度（BF16／FP8／INT8／INT4／NF4）、計算圖展開程度、縮放、KV cache 精度都用同一種分段切換。
- 一個 6px 圓角的細線框，選項之間用 1px 細線分隔
- 未選中：石墨色字，hover 時底色變紙色
- 選中：整格填墨色、字反白
- 鍵盤焦點：未選中的格子是 2px 墨色框；選中的格子已經是墨色，改成內縮 4px 的紙色框（墨色框在墨色底上看不見）
- 單選的分段（精度、KV cache 精度）是 radiogroup：整組只佔一個 Tab 停點，方向鍵 / Home / End 切換（`src/lib/radios.js`）
- 數字選項用 tabular-nums
- 精度是兩段，同一個 radiogroup：前一段是實際的 Hugging Face repo（「原始」+ 官方量化版 AWQ／GPTQ／FP8，選了就換成那個 repo），後一段開頭是灰底的「估算」標籤，接著只估權重大小的格式；已經有官方版的格式不再估。窄螢幕兩段各佔一行，不靠橫向捲動藏選項
- 模型選單只列原始模型，官方量化版收在它底下（列上標「N 個量化版」），搜尋時打出量化方式才單獨列出
- 模型選單的「更多 N／收起」是文字按鈕，固定在系列按鈕列的右上角，展開收起都不換位置
- 縮放是「− 比例 +」三格：比例那格不是 100% 時回到 100%，已經是 100% 時縮到符合畫布寬度（沒有另外的「符合寬度」按鈕）

### Chips
- 紙色底、1px 細線、4px 圓角、等寬字 0.8rem（`--fs-label`）
- 術語總覽裡，目前模型用到的術語用墨色字加尺規線邊框；其他用石墨色字

### Cards / Containers
- **Corner Style:** 8px
- **Background:** 頁色
- **Shadow Strategy:** 無，見 Elevation
- **Border:** 1px 細線
- **Internal Padding:** 16×20
- 面板裡不再套第二層有邊框的面板；次一層的區塊（記憶體計算機、核對說明）用紙色底區分
- 核對只有一個入口：摘要卡第一行的狀態（圓點＋文字）後面接一個文字按鈕。內建資料時是「用 Hugging Face 核對」（連線中顯示「連線中…」，失敗就在原地接「連不到 huggingface.co」和「重試」）；讀過 Hugging Face 後是「改回內建資料」。右上角的來源只是一個標籤，不是切換

### Callouts（提示區塊）
- 1px 淡色邊框（語意色 28% 混細線）、語意色淡底、6px 圓角，左側 15px 線條圖示
- 標題用語意色、500 字重；細節收在可展開的「哪些資料受影響」裡
- 錯誤標題說是哪一種問題（「連不到 Hugging Face」「找不到 config.json」），內文說還能怎麼做；不提開發環境（預覽頁面之類）
- 換模型讀不到時，原本在看的模型留在畫面上，提示放在上面，附「重試」按鈕和一行「相近的內建模型：A、B、C」（文字連結，最多 3 個，不含畫面上已經在看的模型）；一打開網址就讀不到時，改顯示預設的內建模型。需要授權（401／403）的說明旁邊有「回到 上一個模型」

### Inputs / Fields
- 頁色底、1px 細線、6px 圓角，內距 6×10
- Focus：邊框變尺規線色，鍵盤焦點再加 2px 墨色焦點框
- 模型輸入框用等寬字，右側有 `/` keycap 提示快捷鍵，載入中時換成「載入中…」

### Navigation（分頁）
- 純文字分頁，選中時文字變墨色、底下 2px 墨色線；未選中是石墨色
- 分頁之間 20px，沒有底色、沒有外框
- 摘要卡的細節區用同樣的樣式，加一個會翻轉的小箭頭，表示可以展開和收起

### Keycap
- 等寬字 0.72rem（`--fs-meta`）、石墨色、1px 細線、底邊 2px，4px 圓角。用來標示鍵盤快捷鍵

### Graph Node（標誌元件）
- 方塊分上下兩半：上半是名稱和說明（一般字體、石墨色），下半是資料（輸出形狀、權重形狀，等寬字），中間一條細線。說明只是權重形狀時不重複顯示。收起的群組也一樣，輸出形狀在細線下面
計算圖上的方塊是整個介面唯一有色彩的地方。
- 寬 236px、6px 圓角、1.5px 分類色邊框、分類色 wash 底、左側 5px 分類色條（inset box-shadow）
- 標題 500 字重 0.9rem；形狀標記（`→ [B, T, 896]`）用等寬字、石墨色
- 可以展開的方塊前面有 SVG chevron（展開時轉 90°，`<details>` 和權重樹用同一個），術語旁有圓形 `?`
- 群組框（Decoder Layer）用 8px 圓角虛線；重複次數用墨色底的小標籤 `× 24`

## Do's and Don'ts

### Do:
- **Do** 把數字放在第一眼看得到的位置，用等寬字加 tabular-nums。
- **Do** 選中狀態用墨色填滿或墨色底線。
- **Do** 分類色只用在計算圖、層條和資料圖上，而且每個顏色都要對應一種 block。
- **Do** 把操作說明放進 title 提示或術語卡，畫面上只留標籤。
- **Do** 圓角只用 4、6、8px，依元件大小選。
- **Do** 間距落在 4px 格線上。

### Don't:
- **Don't** 用藍色或任何分類色當按鈕、連結、分頁或標題的顏色。
- **Don't** 在面板裡再套一層有邊框的面板，或用彩色左邊條（border-left 色條）做提示區塊。
- **Don't** 用全大寫加字距的標籤、700 以上的字重或斜體強調。
- **Don't** 用 ✓、✗、⚠ 這類符號或 emoji 當圖示；狀態用小圓點加文字。
- **Don't** 用藥丸形（999px 圓角）的按鈕或標籤。
- **Don't** 給靜止的面板、卡片或按鈕加陰影。
- **Don't** 在控制項下面寫一句說明它怎麼用。
- **Don't** 用藍灰或純灰的中性色；新顏色要從暖中性色的那組 token 取。
