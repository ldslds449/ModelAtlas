---
name: add-model-architecture
description: Add support for a new Hugging Face model (a new model_type, a new architecture, a new vision encoder, or a quantized checkpoint) to this transformer computation-graph viewer. Use when asked to "add model X", "support model_type Y", "the graph for Z is wrong", or when `npm run check` fails for a model.
---

# 新增模型架構

這個網站把 Hugging Face 的 `config.json` 轉成計算圖。每個架構是一個**模板**：`config → spec → 圖（IR）`。
渲染器只認得 IR 的四種節點，所以新增模型**只改 `src/archs/`（和範例、術語），不用碰元件**。

完成的標準：`npm run check` 全部通過，`npm run build` 成功，新模型的圖在瀏覽器裡看起來對。

## 0. 先蒐集資料

1. 拿到模型的 `config.json`（`huggingface.co/<id>/raw/main/config.json`）。連不到網路時請使用者提供。
2. 找到 Transformers 的實作 `transformers/models/<type>/modeling_<type>.py`，看 `DecoderLayer.forward`、`Attention.forward`、`MLP.forward` 的順序和權重名稱。
3. 有 safetensors header 更好（權重名稱以 checkpoint 為準）：
   `node tools/check-archs.mjs --hf <org/name>` 會自動下載 header 比對（需要網路）。

## 1. 決定要改哪裡（由簡到難）

| 情況 | 做法 |
|---|---|
| Llama 類 decoder，只差 bias / QK-Norm / sliding window / Gemma 式 norm / 合併 QKV | 在 `src/archs/decoder.js` 的 `VARIANTS` **加一行**，例如 `olmo2: { qkNorm: true }` |
| 多模態模型的語言部分是已知架構 | 在 `src/archs/common.js` 的 `TEXT_TYPE` 加 `外層 model_type → 語言 model_type`；權重前綴不是 `model.` 時在 `src/archs/vision/shared.js` 的 `LM_PREFIX` 加一筆 |
| 新的視覺編碼器 / projector | 在 `src/archs/vision/` 新增檔案，加到 `vision/index.js` 的 `ENCODERS` |
| decoder 有新的子結構（例如 MLA、新的 FFN） | 在 `src/lib/graph/blocks.js` 加一個可重用的 block，再在 `VARIANTS` 用旗標啟用 |
| 結構完全不同（encoder、hybrid、多條 residual…） | 新增 `src/archs/<name>.js`，加到 `src/archs/index.js` 的 `ARCHS`（放在 `decoder` 前面） |

不確定的時候：先加 `VARIANTS` 一行跑 `npm run check`，看差在哪裡再決定。

## 2. 架構檔的格式

```js
// src/archs/myarch.js
import { root, res, op, grp, par } from "../lib/graph/ir.js";
import { attnGrp, gatedMlp, normGrp, embedding, lmHead, layerStack } from "../lib/graph/blocks.js";

export default {
  id: "myarch",                       // 會存在 s.family
  name: "MyArch",
  modelTypes: ["myarch"],             // 或 match(mt, c, cfg) => bool
  spec(c, cfg, { mt, arch, warnings }) {
    // c 是合併過 text_config 的 config；回傳的 s 只放畫圖需要的數字
    // 通用元件會讀這些欄位：H L nh nkv hd I V maxPos act norm("rms"|"layer") eps tie moe{E,k,I,sharedI}
    return { H: c.hidden_size, L: c.num_hidden_layers, nh: c.num_attention_heads, nkv: c.num_key_value_heads ?? c.num_attention_heads,
      hd: c.head_dim ?? c.hidden_size / c.num_attention_heads, I: c.intermediate_size, V: c.vocab_size,
      maxPos: c.max_position_embeddings, act: c.hidden_act, norm: "rms", eps: c.rms_norm_eps, tie: c.tie_word_embeddings ?? false };
  },
  build(s) {
    const x = ["B", "T", s.H], L = "model.layers.{i}";
    return root(
      op("input_ids", { kind: "io", shape: ["B", "T"] }),
      embedding(s, x, "model.embed_tokens.weight"),
      grp("Decoder Layer", { kind: "layer", shape: x, repeat: s.L, rvar: "i" }, [
        res(normGrp(s, "RMSNorm", L + ".input_layernorm", x),
            attnGrp(s, x, { P: L + ".self_attn", names: { q: "q_proj", k: "k_proj", v: "v_proj", o: "o_proj" }, rope: true, causal: true, bias: { qkv: false, o: false } })),
        res(normGrp(s, "RMSNorm", L + ".post_attention_layernorm", x), gatedMlp(s, x, L + ".mlp", s.I))]),
      normGrp(s, "Final RMSNorm", "model.norm", x),
      lmHead(s, x),
      op("logits", { kind: "io", shape: ["B", "T", s.V] }));
  },
  // 選填：
  kv: s => ({ perTok: 2 * s.L * s.nkv * s.hd * 2, full: 2 * s.L * s.nh * s.hd * 2 }),   // KV cache bytes / token（BF16）
  // 重點整理分兩個主題，每點用 k(子分類, 文字) 標子分類（import { k } from "../lib/keypointTopics.js"）
  //   推論：cost 計算量與速度 · mem 記憶體 · ctx 位置與長度 · arch 結構特色 · vis 視覺 · use 用法
  //   訓練：mem 記憶體 · tune 微調 · obj 目標與優化器 · stable 穩定性 · arch 結構細節
  // 計算量、權重 / 訓練記憶體、視覺 token 數由 src/lib/keypoints.js 自動補上
  keyPoints: (s, { kv, total, active, moe }) => ({
    infer: [k("mem", "KV cache 每 token …"), k("ctx", "RoPE θ …、sliding window …")],
    train: [k("stable", "QK-Norm：…"), k("obj", "router 負載平衡 loss …")],
  }),                                                                                  // 一句話一個重點，術語名稱會自動加上說明
  sections: (s, { yes, attnKind, ffn }) => [["架構", [["層數", s.L]]]],                // 摘要「架構細節」分頁的表；不給就用通用的
  dims: s => [["hidden", s.H], ["層數", s.L]],                                         // 摘要上方「維度」那一排；不給就用通用的。保持精簡（約 6–8 個）
  layers: s => [{ label: "序列混合", cells: [...], legend: { key: { name, color, find } } }], // 摘要「每層結構」分頁的類型條；通常不用給（見下面）
};
```

### 摘要卡片的版面（`src/components/SummaryCard.svelte`）

為了閱讀不累，摘要分兩層，**新增資訊時放到對應的位置，不要全部攤在最上面**：

1. 永遠看得到：名稱、核對標章、「規模」（參數 / 每 token 啟用 / 權重大小）和「維度」（`dims`）。
2. 細節分頁，一次只顯示一個（選過的會記住）：
   - 每層結構：`layers`（或 `src/lib/layers.js` 自動產生）
   - MoE：有 `s.moe` 才出現（`MoePanel.svelte`）
   - 量化：有 `quantization_config` 才出現（`quantInfo` 的 `label`、`rows`）
   - 參數與記憶體：參數分布、各量化格式的權重大小、KV cache（用 `kv`）
   - 架構細節：`sections`（每區一個小表；值用一般字體，術語自動加說明）

側欄的「重點整理」是 `keyPoints`：推論 / 訓練兩個主題，底下依子分類分組（`src/lib/keypointTopics.js`）。新的一類重點先看能不能放進現有子分類，真的放不下才在 `TOPICS` 加子分類。

## 3. 圖的 IR（`src/lib/graph/ir.js`）

- `op(label, {kind, shape, sub, w, from, to})`：一個運算方塊。
- `grp(label, {kind, shape, sub, repeat, rvar, badge}, children)`：可展開的群組；`repeat` 會顯示「× N」。
- `res(...children)`：residual，輸出 = 輸入 + children。
- `par([{label, c: [...]}, ...])`：並排的分支。

規則：

- `kind` 決定顏色：`io emb attn mlp norm rope sh mm sm ew layer`。
- `shape` 寫**輸出**維度，用 `"B"`、`"T"` 表示 batch 和序列長度，其他寫數字。**維度是這個網站最重要的資訊**，每個方塊都要有。
- `w: [[權重名稱, shape], ...]`：名稱用 **safetensors checkpoint 的命名**（不是 Transformers runtime 的 module 名稱），shape 是 PyTorch 的 `[out, in]`。
- 名稱裡的變數：`{i}` 層、`{e}` expert、`{j}` `{k}` 其他重複。外層的 `grp` 要設 `rvar` 對應。起點不是 0 的層寫 `{L<起點>+i}`。
- 每一層種類不同（sliding / full、linear / full attention、某幾層多一個結構）時用 `layerStack(types, makeLayer, {special, prefix, x})`，它會自動把週期合併成「Layer Block × n」，層號也會算好。
- `from` / `to`：不在主流程上的輸入 / 輸出（例如 DeepStack 送到語言模型某幾層），畫成小標。
- **每層的類型條**（摘要「每層結構」分頁的「序列混合 / FFN / 視覺編碼器」）由 `src/lib/layers.js` 從 spec 自動產生：
  `s.layerTypes`（每層的 attention 種類，例如 `sliding_attention`、`full_attention`、`linear_attention`）、
  `s.ffnTypes`（`"moe"` / `"dense"`，有混合時才需要）、`s.moe`、`s.ple`、`s.vis`。新的層類型要在 `layers.js` 的 `ATTN` 加名稱、顏色和「在圖上看」的 label。
- **MoE**：spec 的 `s.moe` 要有 `{E, k, I, sharedI, sharedN, sharedGate, router, normTopk, nGroup, topkGroup, scale, auxCoef}`（沒有的填 null），摘要的「MoE」分頁和計算圖會自動用。
- 方塊 label 會用來對應術語（`src/lib/glossary.js` 的 `NODE_TERMS`）：沿用現有的名稱（`Self-Attention`、`MLP`、`MoE`、`RMSNorm`、`LM Head`、`Token Embedding`…）就會自動有 `?` 說明。

常用 block（`src/lib/graph/blocks.js`）：`lin`、`normGrp`、`ropeGrp`、`headSplit`、`attnGrp`、`gatedMlp`、`moeGrp`、`mlp2`、`embedding`、`lmHead`、`layerStack`。新的通用結構請加在這裡，不要寫死在架構檔。

## 4. 量化

量化的 checkpoint **不用另外寫模板**：`src/lib/quant.js` 會讀 `quantization_config`，把 `qweight / scales / qzeros`、`weight_scale_inv`、`absmax`、`_blocks` 等合併回邏輯權重，shape 還原後再和模板比對。

- 新的量化格式：在 `quantInfo` 加一個分支（`bits`、`bpw`、`short`、`label`、`rows`），在 `AUX`（附屬 tensor）和 `unpack`（打包的 shape 怎麼還原）加規則。
- 不會被量化的權重由 `NEVER` 和 `modules_to_not_convert` 決定。
- `tools/trace_model.py` 會移除 `quantization_config`，trace 的是未量化的結構。

## 5. 範例、trace、術語

1. **模型檔**：新增 `models/<org>/<name>.json`，**一個模型一個檔案，不要改別的模型的檔案**。格式（定義在 `src/lib/modelData.js`）：
   ```json
   {
     "id": "org/name",                  // 和路徑一致
     "family": "qwen3",                 // 模型系列，見 modelData.js 的 FAMILIES（選單分組和上方的系列篩選按鈕；新系列先加進去）
     "modalities": ["text","image"],    // 選填；沒寫時從 config 判斷
     "order": 100,                      // 系列內順序，選填
     "trace": true,                     // 要不要由 GitHub Actions 產生 trace
     "note": "哪些欄位是推測的",          // 只有 config 不是官方原檔時才寫
     "revision": "<config.json 取自的 commit sha，40 字元；選填但建議寫>",
     "sources": ["https://huggingface.co/org/name/blob/<revision>/config.json"],
     "expect": { "params": 123456789, "from": "trace" },
     "config": { ... }                  // config.json 快照：畫圖需要的欄位 + torch_dtype + quantization_config
   }
   ```
   - `expect.params` 優先用可靠來源：trace 的 `num_params`、safetensors header、官方公布的數字，`from` 寫 `trace` / `header` / `official`。都沒有時才用模板算出的值，`from` 寫 `template`（之後模板有任何變動都會被 `npm run check` 抓到）。
   - 官方數值和模板不一致時，**不要改 expect 去配合模板**，要修模板。
2. **trace**：`"trace": true` 後 push，GitHub Actions 會產生 `public/graphs/<org>__<name>.json`。本機：`python tools/trace_model.py org/name`（Hub 沒有 config 時會自動改用模型檔的 `config`）或 `python tools/trace_model.py --config models/org/name.json`。
3. **術語**：新概念（新的 attention、新的 norm…）在 `src/lib/glossary.js` 的 `TERMS` 加一筆，並在 `NODE_TERMS` 對應方塊 label。格式見檔案開頭的註解。
   還沒普及、只有單篇論文提出的方法，再把 id 加進 `src/lib/research.js` 的 `RESEARCH`：它會列在「論文庫」而不是術語百科，其他寫法都一樣。
   一個術語分散在三個檔案，**每一筆都要四樣齊全**（`npm run check` 會檢查）：

   | 欄位 | 檔案 | 寫什麼 |
   |---|---|---|
   | `plain`（為什麼需要它） | `src/lib/glossaryIntro.js` | 先講**原本遇到什麼問題**或**它拿來做什麼**，再用一個生活化的比喻讓完全不懂的人也能懂。不要一開頭就丟公式或縮寫 |
   | `what` + `formula`（怎麼做） | `src/lib/glossary.js` | 帶入公式，重點是**為什麼這樣設計**：每一項在解決上面哪個問題、拿掉會怎樣 |
   | 優缺點 `{vs, pros, cons}` | `src/lib/tradeoffs.js` | 和誰比（`vs`）、好處、代價。每個術語都要有，不只是「有得選」的設計 |
   | `uses`（用途 / 常見在哪裡） | `src/lib/glossaryIntro.js` | 實際用在哪些模型、哪些情境 |

   同一類有好幾種做法的術語（各種 norm、各種 attention…）再加 `traits`：「做法的特點」清單，一點寫成「標籤：說明」，同類術語用一樣的標籤（例如 norm 都寫統計、不變性、參數），讀者才能對照。
   比較表（`src/lib/comparisons.js`）的演進寫在 `src/lib/evolution.js`：每一步寫「問題 → 做法」、年份，目前主流的標 `main`，最後用 `now` 一句話講現況。新增比較表時一起補。

   卡片上的順序就是讀者的閱讀順序：**為什麼需要它 → 公式和設計 → 優缺點 → 用途 → 這個模型的參數**。寫作原則：
   - **以完全不懂的人為準**：第一次出現的名詞要先白話解釋（例如「hidden 向量 = 模型內部代表一個 token 的一串數字」），不要假設讀者知道 attention、softmax。
   - 一句話一個重點，用具體數字舉例（「8 個 query head 共用 2 個 KV head」比「減少 KV head 數」好懂）。
   - 能畫圖就畫圖（`diagram`，見下面）。只有真的沒有空間結構可畫的概念才省略，`npm run check` 會列出沒有圖解的術語。
   - **照範本的語氣和長度寫**：動手前先讀這幾個寫好的術語，新的寫得像它們就對了。
     - `kvcache`、`rope`、`gqa`（`src/lib/glossaryIntro.js`）：`plain` 的標準寫法。一段 3–5 句、約 100–200 字，第一句講問題，接著用日常的比喻（筆記、讀者、旋轉角度），最後一句點出它怎麼解決。
     - `gdn`：從頭到尾的完整範本。`plain` 用「筆記本」比喻，`what` 和 `formula` 每一步都說明為什麼這樣設計，優缺點寫明和誰比，圖解有 5 張，從具體例子講到總覽。
     - 好的開頭：「Attention 本身不知道字的先後順序，『狗咬人』和『人咬狗』對它來說是一樣的。」先講問題，用一個看得到的例子。
     - 不好的開頭：「RoPE 是一種將位置資訊編碼至 query 與 key 的旋轉式位置編碼方法。」這是定義，不是問題，沒學過的人看不懂。
   - **用詞照 `tools/glossary-style.mjs`**。檔案裡有四張表：`KEEP_EN` 列保留英文的詞（token、head、hidden、KV cache…），`ZH` 列一律用中文的詞，`PREFER` 列大陸用語和台灣用法的對照，`SIMPLIFIED` 列常見簡體字。`npm run check` 看到 `PREFER` 左邊的詞或簡體字就會失敗。`plain` 太短、太長，或一開頭就是公式，會顯示黃色警告。
     - 排版：中文和英文、數字之間空一格（「GQA 讓幾個 head 共用」），標點用全形，引號用「」。
     - 「推論」是 inference，「推理」留給 reasoning。
     - 加新詞到 `PREFER` 前先想一下兩岸是不是都用、只是意思不同（例如「文件」「項目」「循環」）。這種詞不要加，會誤判。
   - **數學式用 LaTeX**（KaTeX）：`summary`、`what`、`formula`、`notes`、優缺點裡都可以寫 `$...$`（行內）或 `$$...$$`（獨立一行）。反斜線多的字串用 ``String.raw`...` ``，例如 ``String.raw`$\mathrm{softmax}(QK^\top/\sqrt{d})V$` ``。
   - `formula` 每一行：整行是 `$...$` 時用 display 排版；後面隔**兩個以上空白**可以接一段說明（說明裡也能有 `$...$`）。例：``String.raw`$\beta=\sigma(W_\beta x)$    寫入強度` ``。
   - 寫錯的式子不會讓頁面壞掉（KaTeX 會用紅字顯示原文），但改完請打開術語總覽確認沒有紅字。
   - **圖解**（`diagram`，`src/components/diagrams/` 的 SVG，在 `Diagram.svelte` 的 `MAP` 註冊）：圖要畫「機制」（資料怎麼流、形狀怎麼變），不是把文字放進方框。
     **一個術語可以有多張圖**（`diagram: ["gdn-memory", "gdn-rw", …]`）：概念有好幾個步驟時，一張圖講一件事，照閱讀順序排，最後一張放「合起來」的總覽（例：Gated DeltaNet 是「記憶放在哪」→「怎麼存、怎麼讀」→「為什麼要 delta rule（貓→狗的例子）」→「gate 讓舊記憶淡掉」→ 完整流程）。多張圖時每張給 `Figure` 一個 `title`。
     用具體的小例子（同一個 key 先存貓再存狗、6 個 vs 12 個 token）比只畫符號直白；符號流程圖放在最後，讀者已經懂每一步時再看。`caption` 用一兩句話說圖在講什麼。顏色用 `Figure.svelte` 的 class（`attn`、`mlp`、`norm`、`emb`、`rope`…），深色模式會自動跟著變。
     有上下標或數學符號的標籤用 `<Tex x y anchor tex>`（KaTeX，位置和 `<text>` 一樣給基線），不要用 `W_gate`、`t₄` 這種純文字；`caption` 也可以寫 `$...$`。
     方框要留夠寬度給文字（`Tex` 字比 `<text>` 大），畫完在術語總覽淺色 / 深色都看一次，確認文字沒有超出框、標籤沒有疊在線上、右邊沒有被裁掉。

## 6. 驗證（一定要做）

```bash
npm run check                                  # 所有模型檔：格式、建圖、validateGraph、expect.params、和 trace 比參數量與 shape
npm run check -- --id org/name                 # 只檢查一個
npm run check -- --config cfg.json             # 還沒放進 models/ 的 config.json 或模型檔
npm run check -- --config cfg.json --header header.json   # 和 safetensors header 比對名稱與 shape
npm run check -- --hf org/name                 # 直接讀 Hugging Face（需要網路）
npm run build
```

- `validateGraph` 的錯誤（變數沒代入、名稱重複、shape 不是正整數）一定要修。
- 參數量和 trace / header 相差 ≥ 0.5% 代表模板漏了結構。
- 名稱和 trace 不同是正常的（trace 用 runtime 命名），和 **header** 不同才要修。
- 最後用 `npm run dev` 打開 `?model=<id>`，確認：圖沒有被截斷、每個方塊都有輸出維度、`?` 術語按鈕能開、「權重 Tensors」分頁沒有對不上的警告。

## 不要做的事

- 不要為單一模型在元件（`src/components/`）裡寫特例；需要的資訊放進 spec 或 IR。
- 不要改 `public/graphs/` 的 JSON，它們由 `tools/trace_model.py` 產生。
- config 沒有的數值不要硬編在模板裡；用 `c.xxx ?? 預設值`，並在 `warnings` 說明。
