/*
 * 術語的優缺點：選擇這個設計（相對於常見的替代方案）的好處和代價。
 * 每個術語都要有：講解的順序是「為什麼需要（glossary 的 plain）→ 怎麼做（what / formula）→ 優缺點 → 用途」。
 * key 是 glossary.js 裡 TERMS 的 id。vs：拿來比較的對象（顯示在標題旁）。
 */
export const TRADEOFFS = {
  "global-attention": {
    vs: "Sliding window attention",
    pros: ["單層就能使用遠距離的資訊。"],
    cons: ["長序列的 prefill 計算量較大，生成時要保留可見前文的 KV cache。"],
  },
  lightning: {
    vs: "對所有歷史 token 做 softmax 注意力",
    pros: ["每層的歷史矩陣大小固定，處理長序列時減少讀取歷史資料的成本。"],
    cons: ["較早的訊息會隨時間衰減，個別 token 的細節也可能在累加時流失。"],
  },
  "cross-attention": {
    vs: "把兩種輸入合併成同一段序列",
    pros: ["輸入特徵可先算好，讓生成過程重複使用。"],
    cons: ["交叉注意力層需另外保存輸入的 K 和 V。"],
  },
  "alibi": {
    vs: "學習式絕對位置嵌入",
    pros: ["線性偏置可直接依距離算出，沒有固定長度的位置表。"],
    cons: ["固定斜率會壓低遠處 token 的分數。"],
  },
  "dsa": {
    vs: "對所有歷史 token 做完整注意力",
    pros: ["主 attention 只讀取索引選出的位置。"],
    cons: ["索引器有額外成本，選錯位置時可能略過關鍵訊息。"],
  },
  "kda": {
    vs: "隨序列增長的 KV cache",
    pros: ["每層的歷史狀態大小固定。"],
    cons: ["歷史壓進固定大小的矩陣後，較難精確找回單一 token 的細節。"],
  },
  "engram": {
    vs: "一律透過注意力和 FFN 重建短語特徵",
    pros: ["只需讀取少數表格列就能取用短語特徵。"],
    cons: ["大型查表矩陣仍要儲存，不同短語也可能落到同一個雜湊位置。"],
  },
  "compressed-attn": {
    vs: "對所有較早的 token 做 attention",
    pros: ["較少的遠距 KV 項目，節省長 context 的記憶體與讀取量。"],
    cons: ["合併會失去個別 token 的細節。CSA 另有索引器的成本。"],
  },
  "shared-kv": {
    vs: "每一層各自建立 KV cache",
    pros: ["減少 K、V 投影與 KV cache 記憶體。"],
    cons: ["共用的層無法依自身的 hidden 重新產生 K、V。"],
  },
  "per-layer-embedding": {
    vs: "只在輸入端查 token embedding",
    pros: ["逐層提供 token 專屬資訊，每個 token 只查表中對應的一列。"],
    cons: ["完整的逐層查表仍會增加權重大小，各層也多了投影與 gate。"],
  },
  "mhc": {
    vs: "單條 residual connection",
    pros: ["可在多條 stream 之間交流資訊，並限制舊訊號的混合幅度。"],
    cons: ["需要維護多條 stream，混合也增加權重與運算。"],
  },
  "mamba2": {
    vs: "每層都保留完整 KV cache 的 attention",
    pros: ["Mamba-2 層的狀態大小固定，長 context 時也能逐 token 更新。"],
    cons: ["固定大小的狀態會濃縮前文，逐字找回某個早期 token 較困難。"],
  },
  "attention-sink": {
    vs: "softmax 僅在可見 token 間分配機率",
    pros: ["head 可以降低從所有可見 token 取得的訊號。"],
    cons: ["增加每個 head 的分數參數，模型也需要在訓練中學會何時使用。"],
  },
  "short-conv": {
    vs: "每個 token 分開做線性投影",
    pros: ["以固定大小的卷積狀態加入局部序列資訊。"],
    cons: ["單層卷積只涵蓋 kernel 視窗，較遠的資訊需要其他層傳遞。"],
  },
  "nope": {
    vs: "每個 attention 層都使用 RoPE",
    pros: ["省略該層的旋轉步驟，保留直接比對 Q、K 的路徑。"],
    cons: ["該層少了一個明確表示相對位置的機制。"],
  },
  kquant: {
    vs: "GPTQ / AWQ（每 128 個權重一組 FP16 scale）",
    pros: ["scale 也量化，同樣 4-bit 等級下 block 可以切得更小，誤差更低", "同一個檔案可以混用位元數，把位元留給敏感的權重", "CPU、Apple Silicon、一般顯示卡都有 kernel，一個檔案就能跑"],
    cons: ["主要給 llama.cpp 系列使用，PyTorch / vLLM 的支援較少", "反量化步驟比較多，大 batch 的吞吐量通常不如 GPU 專用格式"],
  },
  "mxfp4": {
    vs: "以 BF16 儲存所有專家權重",
    pros: ["明顯減少專家矩陣的儲存空間與載入時的頻寬需求。"],
    cons: ["4-bit 表示會引入量化誤差，執行速度取決於硬體與 kernel。"],
  },
  attention: {
    vs: "linear attention / RNN",
    pros: ["每個 token 都能直接看到任何一個前面的 token，精確找回很久以前的資訊（retrieval、複製）最強", "訓練時整段序列可以平行計算，硬體利用率高"],
    cons: ["計算量和序列長度平方成正比，長 context 的 prefill 很貴", "KV cache 隨長度線性成長，decode 時每一步都要讀完整個 cache"],
  },
  gqa: {
    vs: "MHA / MQA",
    pros: ["KV cache 和 decode 讀取的頻寬按 nkv / nh 縮小，長 context、大 batch 推論省很多", "品質接近 MHA，比 MQA（只有 1 組 KV）穩定"],
    cons: ["K、V 的表達能力比 MHA 少，KV heads 太少時品質會掉", "tensor parallel 切 head 時，KV heads 數量限制了能切幾份（不夠時要複製）"],
  },
  mla: {
    vs: "GQA / MHA",
    pros: ["KV cache 比 GQA 還小很多（DeepSeek-V3 約是 MHA 的 1/71），長 context、大 batch 的推論成本大降", "展開後每個 head 仍有不同的 K、V，論文報告品質不輸 MHA，比 GQA 好"],
    cons: ["結構複雜：RoPE 要拆成獨立的一段、要用矩陣吸收才省得到計算，推論框架需要專門的 kernel", "decode 時要在 latent 空間做比較多的矩陣乘法，算力需求比 GQA 高（用算力換頻寬）"],
  },
  residual: {
    vs: "沒有 residual 的深層網路",
    pros: ["很深的網路也能訓練：資訊和梯度都有一條直通的路，不會一層層衰減", "每層只需要學「修改量」，學不好時至少不會把原本的資訊弄壞"],
    cons: ["每層的輸出一直加上去，數值會越來越大，需要 norm（或 Gated Residual 這類設計）控制", "所有層共用同一條 residual stream，寬度固定，資訊可能互相擠壓"],
  },
  embedding: {
    vs: "one-hot 編碼",
    pros: ["把幾萬到幾十萬個 token 壓成幾千維的向量，意思相近的 token 向量也相近", "只是查表，幾乎不用計算"],
    cons: ["詞表越大表越大（例如 15 萬 × 4096 ≈ 6 億參數），小模型裡佔很大比例", "很少出現的 token 學得不好；換 tokenizer 就得重新訓練"],
  },
  lmhead: {
    pros: ["一次就替詞表裡所有 token 打分，取樣、beam search 都直接用", "和 embedding 共用權重時不增加參數"],
    cons: ["詞表很大時是一個很寬的矩陣乘法，在小模型裡佔不少計算和記憶體", "訓練時 logits 的大小是 序列長度 × 詞表，很吃 activation 記憶體"],
  },
  kvcache: {
    vs: "每一步重算全部",
    pros: ["每生成一個 token 只算自己，不用重算前面所有 token", "prefix 相同的請求可以共用 cache（prompt caching）"],
    cons: ["記憶體隨序列長度和 batch 線性成長，長 context 時常常比權重還大", "decode 變成記憶體頻寬瓶頸，需要 paged attention 等技巧管理碎片"],
  },
  sliding: {
    vs: "Global Attention",
    pros: ["KV cache 有上限（只留 window 個 token），長 context 記憶體固定", "計算量和長度成線性"],
    cons: ["單層看不到 window 以外的 token，遠距離資訊要靠多層傳遞，容易遺失", "通常要搭配幾層Global Attention，否則長距離檢索能力明顯變差"],
  },
  softcap: {
    pros: ["避免 logit 爆大，訓練比較穩定", "實作簡單，幾乎沒有額外計算"],
    cons: ["attention 的 soft-cap 和 FlashAttention 等融合 kernel 不一定相容，早期需要特別支援", "cap 是要調的超參數，太小會限制模型表達很尖的分布"],
  },
  "gated-attn": {
    vs: "沒有 output gate",
    pros: ["head 可以選擇「不輸出」，減少 attention sink 和激活值爆大", "訓練更穩定，實驗上有一致的小幅提升"],
    cons: ["q_proj 寬度加倍，多一些參數和計算", "多一個逐元素乘法，kernel 融合要另外處理"],
  },
  gdn: {
    vs: "full attention",
    pros: ["decode 時狀態大小固定，和序列長度無關，沒有 KV cache", "計算量和長度成線性，長 context 很省", "delta rule 會修正舊的關聯，比單純累加的 linear attention 記得準"],
    cons: ["固定大小的狀態裝不下所有細節，精確找回很久以前的某個 token 比較弱", "需要專用的 chunked kernel 才能高效訓練，生態系支援比 attention 少", "通常還是要混用一些 full attention 層"],
  },
  qsa: {
    vs: "dense attention",
    pros: ["長 context 時每個 query 只看固定數量的 token，prefill / decode 都大幅加速", "indexer 先壓縮 key，選 token 本身的成本也降低"],
    cons: ["短 context（幾萬 token 以下）沒有加速，還多了 indexer 的開銷", "選錯 block 就看不到那些 token；需要額外的訓練階段讓 indexer 學會選", "還是要存完整的 KV cache，記憶體沒有省"],
  },
  qknorm: {
    pros: ["attention logit 有上限，大模型訓練比較不會 loss spike", "允許用更大的 learning rate"],
    cons: ["多兩次 normalization 的計算（很小）", "logit 的大小被限制，需要靠 norm 的增益學習溫度"],
  },
  rope: {
    vs: "絕對位置 embedding",
    pros: ["內積只和相對距離有關，不需要位置參數", "可以用 NTK、YaRN 等方法延長 context"],
    cons: ["超出訓練長度直接外推效果差，延長通常要調 base 並再訓練一段", "每層 attention 都要做旋轉，多一點計算"],
  },
  "partial-rope": {
    vs: "全部維度都旋轉",
    pros: ["沒旋轉的維度可以純比對內容，不受距離影響", "超出訓練長度時比較穩定"],
    cons: ["帶位置資訊的維度變少，位置解析度降低", "比例是要選的超參數"],
  },
  mrope: {
    vs: "1D RoPE",
    pros: ["影像 / 影片 token 知道自己在圖上的 (t, h, w) 位置", "文字 token 自動退化成一般 RoPE，不影響純文字"],
    cons: ["每段維度分到的頻率變少，單一方向的位置解析度降低", "位置 id 的計算比較複雜，前處理要知道每張圖的網格大小"],
  },
  abspos: {
    vs: "RoPE",
    pros: ["實作最簡單，加法就好", "不需要在 attention 裡做任何改動"],
    cons: ["超過訓練長度就沒有對應的向量，完全不能延長 context", "位置是絕對的，模型要自己學相對距離"],
  },
  glu: {
    vs: "一般 FFN（GELU / ReLU）",
    pros: ["同樣參數量下品質較好，是現在 decoder 的主流", "gate 讓 FFN 可以逐元素選擇要放行哪些特徵"],
    cons: ["多一個矩陣，intermediate 要縮成約 8/3 倍 hidden 才維持參數量", "激活值多一份，訓練記憶體稍增"],
  },
  moe: {
    vs: "dense FFN",
    pros: ["總參數（知識容量）很大，但每個 token 的計算只跟 k 個 expert 有關", "同樣訓練算力下，品質通常比同計算量的 dense 模型好"],
    cons: ["所有 expert 都要放進記憶體，部署需要的 GPU 記憶體看的是總參數", "需要負載平衡（aux loss 或 bias），不然 token 會擠到少數 expert", "多卡時要 all-to-all 通訊；小 batch 推論時每個 expert 分到的 token 少，效率差", "微調比 dense 難，容易 router 崩掉"],
  },
  prepost: {
    vs: "Post-LN",
    pros: ["Pre-LN：residual 路徑乾淨，深層也好訓練，不太需要 warmup"],
    cons: ["Pre-LN：越深的層對 residual stream 的影響越小，深層有點浪費；最後要補一個 final norm", "Post-LN 調好時品質可能稍好，但很難訓練得穩"],
  },
  rmsnorm: {
    vs: "LayerNorm",
    pros: ["不減平均、沒有 β，計算和參數都比較少", "效果和 LayerNorm 相近，是現在 decoder 的主流"],
    cons: ["不做中心化，輸入有很大的平均偏移時沒辦法消掉", "和 LayerNorm 的權重不能直接互換"],
  },
  gr: {
    vs: "Pre-LN 單一 residual stream",
    pros: ["多條 stream 讓不同層的資訊不必擠在同一個向量裡", "由資料決定的讀寫倍率，比固定的 pre-norm 更有彈性"],
    cons: ["residual stream 變成 n 倍寬，激活值記憶體和頻寬增加", "多了 gate 的計算和參數，實作也比較複雜"],
  },
  tied: {
    vs: "分開的 LM head",
    pros: ["省下一份 vocab × hidden 的參數，小模型能省 1/4 以上", "輸入和輸出共用語意空間，小資料時有正則化效果"],
    cons: ["輸入和輸出的需求不同，大模型分開學通常比較好", "量化或微調時兩邊綁在一起，不能分開處理"],
  },
  ngram: {
    vs: "只用 token embedding",
    pros: ["用很大的查表增加知識容量，幾乎不增加計算", "查哪幾列只看 token id，可以放 CPU 記憶體並提前預取"],
    cons: ["表非常大，總參數和儲存空間大幅增加", "hash 會碰撞，不同 n-gram 可能共用同一列", "推論框架要額外支援查表和預取"],
  },
  mlm: {
    vs: "自回歸（next-token）",
    pros: ["每個 token 都能看左右兩邊，表示適合分類、檢索、抽取", "雙向 attention 讓理解類任務在同樣大小下很強"],
    cons: ["每句只有約 15% 的 token 提供訓練訊號，效率比 next-token 低", "不能直接生成文字", "[MASK] 只在預訓練出現，和實際使用時的輸入不一致"],
  },
  vit: {
    vs: "CNN",
    pros: ["和語言模型用同樣的 transformer，容易接在一起、一起擴大", "Global Attention 一開始就能看整張圖"],
    cons: ["patch 數隨解析度平方成長，高解析度很貴", "需要大量資料預訓練才贏過 CNN（歸納偏置少）"],
  },
  merger: {
    vs: "每個 patch 一個 token",
    pros: ["影像 token 數變成 1/4，語言模型的 context 和計算都省很多", "鄰近 patch 的資訊合在一起，每個 token 資訊量更高"],
    cons: ["空間解析度變低，很小的文字或細節可能變難辨認"],
  },
  projector: {
    pros: ["結構簡單（MLP），很容易把現成的視覺編碼器接到語言模型上", "第一階段可以只訓練 projector，成本很低"],
    cons: ["不壓縮時每個 patch 都是一個 token，影像 token 很多", "固定 pool 成少量 token（例如 Gemma 3 的 256 個）會丟掉細節"],
  },
  "window-attn": {
    vs: "每層都Global Attention",
    pros: ["高解析度圖片的成本從平方降到接近線性", "少數全域層仍然保留整張圖的資訊交換"],
    cons: ["大部分層只看視窗內，跨視窗的關係要等到全域層", "視窗切法和 patch 排列要特別處理，實作比較複雜"],
  },
  deepstack: {
    vs: "只用 ViT 最後一層",
    pros: ["語言模型拿到不同深度（細節 → 語意）的視覺特徵", "不增加影像 token 數，只是加到既有 token 上"],
    cons: ["多了幾個 merger 的參數", "語言模型前幾層要接收額外的輸入，結構比較不通用"],
  },
  "speculative": {
    vs: "逐 token 解碼",
    pros: ["一次目標模型前向可確認多個 token。"],
    cons: ["草稿與驗證都要花算力，收益取決於接受率、批次大小和硬體。"],
  },
  "dflash": {
    vs: "自回歸草稿",
    pros: ["一趟草稿前向即可產生整段候選。"],
    cons: ["區塊內的 token 選擇缺少逐步條件化，尾端候選可能較早被拒絕。"],
  },
  "dflash2": {
    vs: "DFlash",
    pros: ["保留一次平行骨幹前向，並補上相鄰候選間的相依性。"],
    cons: ["多了卷積與路徑選擇成本，路徑也受限於每個位置保留的候選。"],
  },
  "dspark": {
    vs: "固定驗證長度的平行草稿",
    pros: ["逐步修正補回候選相依性，信心排程可減少無效驗證。"],
    cons: ["修正頭有序列延遲，排程效果也取決於信心估計。"],
  },
  "eagle1": {
    vs: "獨立小語言模型",
    pros: ["直接利用目標模型的特徵。"],
    cons: ["特徵預測誤差會沿草稿步驟累積。"],
  },
  "eagle2": {
    vs: "EAGLE-1 的固定草稿樹",
    pros: ["集中驗證額度在更可能被接受的分支。"],
    cons: ["草稿機率偏差會影響分支排序。"],
  },
  "eagle3": {
    vs: "EAGLE-2",
    pros: ["直接最佳化 token 預測，並在訓練時模擬多步草稿。"],
    cons: ["須擷取目標模型的多層特徵並搭配相容的草稿權重。"],
  },
  "eagle31": {
    vs: "EAGLE-3",
    pros: ["著重長上下文下的多步草稿接受率。"],
    cons: ["需要對應訓練的草稿權重。"],
  },
  "eagle4": {
    vs: "固定樹預算的自回歸草稿",
    pros: ["可按硬體和負載調整草稿額度，縮小詞表精算範圍。"],
    cons: ["需要校準執行成本，收益會隨推論引擎與負載改變。"],
  },
  "p-eagle": {
    vs: "自回歸 EAGLE-3",
    pros: ["減少產生多個草稿位置所需的前向次數。"],
    cons: ["平行位置無法依照上一位置實際選中的 token 逐步調整。"],
  },
  mtp: {
    vs: "只預測下一個 token",
    pros: ["推論時當 speculative decoding 的草稿，接受率高時速度快很多", "訓練時多一個目標，表示更有前瞻性"],
    cons: ["多一個模組的參數和訓練計算", "草稿被拒絕時白算；batch 很大時加速有限"],
  },
  quant: {
    vs: "BF16 權重",
    pros: ["權重記憶體和讀取頻寬省一半（8-bit）到四分之三（4-bit），decode 更快", "同一張卡可以放下更大的模型"],
    cons: ["精度有損失，4-bit 時小模型和數學、程式類任務掉比較多", "需要對應的 kernel；部分格式（GPTQ、AWQ）不方便直接繼續訓練", "啟用值（activation）通常還是 16-bit，prefill 的計算量不一定變少"],
  },
  muon: {
    vs: "AdamW",
    pros: ["每個方向的更新幅度相近，實驗上收斂比 AdamW 快", "只存一份 momentum，optimizer 狀態比 AdamW 少一半"],
    cons: ["Newton–Schulz 迭代要做矩陣乘法，每步多一些計算；分散式時要先收齊整個矩陣", "只適用 2D 權重，其他參數還是要 AdamW，要調兩套超參數"],
  },
};
