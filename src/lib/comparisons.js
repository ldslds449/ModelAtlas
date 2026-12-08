/*
 * 術語比較表：同一類設計放在一起比，術語百科裡和術語卡片一起顯示。
 *   id、title、cat（放在哪個類別）、intro（一兩句說明要比什麼）、diagram（選填，表格上方的圖）
 *   cols：欄位標題（第一欄是名稱，不用寫）
 *   rows：{ term（術語 id，可以點過去；沒有對應的術語就省略）, name（沒有 term 時顯示的名稱）, cells：和 cols 一樣長 }
 * 文字可以用 $...$ 寫 LaTeX；用詞照 tools/glossary-style.mjs（npm run check 會檢查）。
 */
export const COMPARISONS = [
  {
    id: "attn-range", title: "Attention 的可見範圍：Full、Sliding、Sparse、Linear…", cat: "Attention 與序列混合", diagram: "attn-compare",
    intro: "每個 token 能看到哪些前文，決定了計算量、KV cache 和長距離查找能力。$T$ 是序列長度，$w$ 是視窗，$k$ 是選出的位置數。",
    cols: ["每個 token 看得到", "Prefill 計算", "Decode 每步", "KV cache / 狀態", "遠距離精確查找", "代表模型"],
    rows: [
      { term: "global-attention", cells: ["全部前文", "$O(T^2)$", "$O(T)$", "隨長度線性成長", "最好", "多數 LLM 的全域層"] },
      { term: "sliding", cells: ["最近 $w$ 個", "$O(Tw)$", "$O(w)$", "固定 $w$ 個 token", "單層看不到，要靠疊層", "Mistral 7B、Gemma 2 / 3、gpt-oss"] },
      { term: "chunked-attn", cells: ["同一段內的前文", "$O(TC)$", "$O(C)$", "最多一段", "跨段看不到", "Llama 4 的局部層"] },
      { term: "static-sparse", cells: ["附近 + 全域 token + 固定間隔", "約 $O(Tw)$", "依樣式", "依樣式", "看樣式，和內容無關", "Longformer、BigBird、GPT-3"] },
      { term: "nsa", cells: ["依內容挑出的區塊 + 摘要 + 視窗", "$O(Tk)$ + 摘要", "$O(k)$ + 摘要", "完整保存，只讀一部分", "好（挑對時）", "DeepSeek NSA 論文"] },
      { term: "dsa", cells: ["索引器挑出的 top-$k$ 個 token", "$O(Tk)$ + 索引器", "$O(k)$ + 索引器", "完整保存，只讀一部分", "好（挑對時）", "DeepSeek V3.2、GLM-5"] },
      { term: "moba", cells: ["router 挑出的區塊", "$O(Tk)$", "$O(k)$", "完整保存，只讀一部分", "好（挑對時）", "Kimi（Moonshot）"] },
      { term: "compressed-attn", cells: ["壓縮後的摘要 + 最近視窗", "約 $O(T^2/r)$", "約 $O(T/r)$", "縮小約 $r$ 倍", "中等", "DeepSeek V4"] },
      { term: "linear-attn", cells: ["固定大小的狀態（整段前文的摘要）", "$O(T)$", "$O(1)$", "固定大小", "較弱", "Mamba、RWKV、GDN、KDA"] },
      { name: "Hybrid（混合）", cells: ["多數層用上面較便宜的方式，少數層用 Full", "介於兩者之間", "介於兩者之間", "只有少數層隨長度成長", "接近 Full", "Gemma 3、Qwen3-Next、Jamba、MiniMax M1"] },
    ],
  },
  {
    id: "head-alloc", title: "Head 怎麼分配 K、V：MHA、GQA、MQA、MLA…", cat: "Attention 與序列混合", diagram: "head-share",
    intro: "query head 的數量通常固定，差別在 K、V 存幾份、怎麼存。KV cache 的大小直接決定長文和大 batch 的 decode 速度。$n_h$：query head 數，$n_{kv}$：KV head 數，$d_h$：head_dim。",
    cols: ["Q 和 K、V 的關係", "每個 token 每層存的數字", "品質", "做 tensor parallel", "代表模型"],
    rows: [
      { term: "mha", cells: ["每個 Q head 一組 K、V", "$2\\,n_h d_h$", "基準", "依 head 切，很容易", "GPT-2、Llama 2 7B、OLMo"] },
      { term: "gqa", cells: ["幾個 Q head 共用一組 K、V", "$2\\,n_{kv} d_h$", "接近 MHA", "KV head 少於卡數時要複製", "Llama 3、Qwen、Mistral、Gemma"] },
      { term: "mqa", cells: ["所有 Q head 共用一組 K、V", "$2\\,d_h$", "略差", "每張卡都要複製", "PaLM、Falcon、StarCoder"] },
      { term: "mla", cells: ["K、V 由一個共用的 latent 還原", "$d_c+d_r$（例：512 + 64）", "接近或超過 MHA", "latent 要複製到每張卡", "DeepSeek V2 / V3、Kimi K2"] },
      { term: "gta", cells: ["每組只存一份，K、V 共用", "約 GQA 的一半", "接近 GQA", "同 GQA", "研究（2025）"] },
      { term: "gla-latent", cells: ["latent 分組，每組給一部分 head", "和 MLA 相近", "接近 MLA", "每張卡只存自己那組", "研究（2025）"] },
      { term: "mfa", cells: ["Q 又多又寬，K、V 一個 head", "$2\\,d_h$（MFA-KR：$d_h$）", "接近 MHA", "同 MQA", "Step-3"] },
      { term: "tpa", cells: ["Q、K、V 寫成外積的和", "$(R_K+R_V)(n_h+d_h)$", "接近或超過 MHA", "依 head 維度切", "研究（T6）"] },
    ],
  },
  {
    id: "head-level", title: "以 head 為單位的設計：MoH、DuoAttention、Hybrid heads、Differential", cat: "Attention 與序列混合",
    intro: "這些做法不改變 K、V 怎麼共用，而是讓不同的 head 做不同的事，或依 token 選用不同的 head。",
    cols: ["做法", "省下或改善什麼", "要重新訓練？", "代表"],
    rows: [
      { term: "moh", cells: ["router 依 token 選 top-k 個 head", "計算量", "要", "MoH-LLaMA3"] },
      { term: "duo-attn", cells: ["retrieval head 存完整 KV，其餘只存 sink + 最近", "長文的 KV cache 和 prefill", "不用（只學 head 分數）", "Llama、Mistral 長文推論"] },
      { term: "hybrid-heads", cells: ["同一層平行放 attention head 和 SSM head", "KV cache，兼顧精確查找和摘要", "要", "Hymba"] },
      { term: "diff-attn", cells: ["兩張 attention 分布相減", "減少雜訊、幻覺、outlier", "要", "DIFF Transformer"] },
      { term: "attention-sink", cells: ["每個 head 多一個只進分母的分數", "讓 head 可以「不看任何 token」", "要", "gpt-oss、DeepSeek V4"] },
    ],
  },
  {
    id: "linear-family", title: "Linear attention 與狀態空間模型怎麼更新狀態", cat: "Attention 與序列混合", diagram: "kv-growth",
    intro: "這些方法都把前文壓進固定大小的狀態 $S$，差別在「怎麼忘」和「怎麼寫」。越下面的方法越能精確地修改記憶。",
    cols: ["更新規則", "遺忘", "遺忘由誰決定", "寫入方式", "代表模型"],
    rows: [
      { term: "linear-attn", cells: ["$S_t=S_{t-1}+k_tv_t^\\top$", "不會忘", "—", "累加", "研究"] },
      { term: "retnet", cells: ["$S_t=\\gamma S_{t-1}+k_tv_t^\\top$", "每個 head 一個固定的 $\\gamma$", "固定", "累加", "RetNet"] },
      { term: "lightning", cells: ["每個 head 固定衰減後累加", "每個 head 一個固定值", "固定", "累加", "MiniMax M1"] },
      { term: "gated-linear-attn", cells: ["$S_t=\\mathrm{diag}(\\alpha_t)S_{t-1}+k_tv_t^\\top$", "逐維", "輸入", "累加", "GLA"] },
      { term: "mamba", cells: ["$h_t=e^{\\Delta_tA}h_{t-1}+\\Delta_tB_tx_t$", "逐通道", "輸入（$\\Delta$）", "累加", "Mamba、Jamba、Falcon Mamba"] },
      { term: "mamba2", cells: ["$A$ 簡化成每個 head 一個純量", "每個 head 一個值", "輸入", "累加", "Nemotron-H、Zamba2"] },
      { term: "deltanet", cells: ["$S_t=(I-\\beta_tk_tk_t^\\top)S_{t-1}+\\beta_tk_tv_t^\\top$", "只修正同一個 key", "—", "delta rule（改寫）", "研究"] },
      { term: "gdn", cells: ["DeltaNet 再乘上 $\\alpha_t$", "每個 head 一個值", "輸入", "delta rule", "Qwen3-Next、Qwen3.5"] },
      { term: "kda", cells: ["delta rule + 逐通道 gate", "逐通道", "輸入", "delta rule", "Kimi Linear、GLM-5.3-Flash"] },
      { term: "rwkv", cells: ["RWKV-7：類 delta rule 的矩陣狀態", "逐通道", "輸入", "類 delta rule", "RWKV-7"] },
    ],
  },
  {
    id: "gen-methods", title: "生成方式：自回歸、speculative、diffusion、looped", cat: "模型架構與生成方式",
    intro: "同樣是產生文字，每一步做什麼、能不能用 KV cache、一次能產生幾個 token 都不一樣。",
    cols: ["每一步", "Attention", "KV cache", "好處", "代價"],
    rows: [
      { term: "autoregressive", cells: ["產生 1 個 token", "causal", "可以", "簡單、生態系最成熟", "延遲和輸出長度成正比"] },
      { term: "speculative", cells: ["草稿猜幾個，大模型一次驗證", "causal", "可以", "輸出不變，速度快 2–3 倍", "要有草稿模型或 MTP 層"] },
      { term: "mtp", cells: ["額外的頭一次預測後面幾個 token", "causal", "可以", "訓練訊號更多，可當草稿", "多一點參數"] },
      { term: "diffusion-lm", cells: ["同時猜所有空格，填好幾個", "雙向", "不能直接用（block diffusion 例外）", "一步多個 token、可以改前面", "品質仍在追趕，長度要事先定"] },
      { term: "looped", cells: ["同一組 layer 多跑幾圈", "causal", "可以（隨圈數增加）", "參數不變，計算深度可調", "延遲隨圈數增加"] },
      { term: "reasoning", cells: ["先產生思考再回答", "causal", "可以", "難題的正確率大幅提升", "輸出 token 多好幾倍"] },
    ],
  },
  {
    id: "prefill-vs-decode", title: "Prefill vs Decode", cat: "推論與服務", diagram: "prefill-decode",
    intro: "同一個請求的兩個階段，資源需求剛好相反，所以推論系統會分開處理。",
    cols: ["Prefill", "Decode"],
    rows: [
      { name: "一次處理", cells: ["整段 prompt（數百到數十萬個 token）", "1 個新 token（每個請求）"] },
      { name: "瓶頸", cells: ["算力（compute-bound）", "記憶體頻寬（memory-bound）"] },
      { name: "影響的指標", cells: ["TTFT（第一個字多久出現）", "TPOT（之後每個字的間隔）"] },
      { name: "主要成本", cells: ["矩陣乘法、attention 的 $O(T^2)$", "讀權重和 KV cache"] },
      { name: "常見最佳化", cells: ["FlashAttention、chunked prefill、prefix caching", "大 batch、GQA / MLA、量化、speculative decoding"] },
      { name: "分離部署時", cells: ["算力強的卡、TP", "記憶體大的卡、大 batch、EP"] },
    ],
  },
  {
    id: "serving-tech", title: "推論服務的常見技術", cat: "推論與服務",
    intro: "這些技術多半可以同時使用，各自解決不同的瓶頸。",
    cols: ["解決什麼問題", "改善的指標", "代價", "在哪裡用"],
    rows: [
      { term: "continuous-batching", cells: ["短請求做完後位置空著", "吞吐量", "排程複雜", "vLLM、SGLang、TGI"] },
      { term: "paged-attention", cells: ["KV cache 預留太多、浪費", "同時能跑的請求數", "kernel 間接讀取", "vLLM 等"] },
      { term: "flash-attention", cells: ["attention 一直搬分數表", "速度、記憶體", "要專用 kernel", "幾乎所有框架"] },
      { term: "chunked-prefill", cells: ["長 prompt 卡住其他人的 decode", "TPOT 穩定", "長 prompt 的 TTFT 稍長", "vLLM、SGLang"] },
      { term: "prefix-caching", cells: ["相同的開頭重複 prefill", "TTFT、成本", "佔記憶體", "vLLM、SGLang、API 的 prompt caching"] },
      { term: "kv-offload", cells: ["GPU 存不下的 prefix 快取", "TTFT（長 prompt、多輪）", "讀回需要頻寬", "LMCache、Mooncake"] },
      { term: "pd-disagg", cells: ["prefill 和 decode 互相干擾", "TTFT 和 TPOT 都更穩", "要傳 KV cache", "大型線上服務"] },
      { term: "kv-quant", cells: ["KV cache 太大", "context 長度、batch", "可能損失精度", "vLLM、TensorRT-LLM、llama.cpp"] },
      { term: "speculative", cells: ["decode 一步只出一個 token", "TPOT", "要有草稿模型", "vLLM、SGLang、TensorRT-LLM"] },
    ],
  },
  {
    id: "parallelism", title: "平行化：DP、TP、PP、EP、CP", cat: "平行化", diagram: "par-tp",
    intro: "大模型的訓練和推論通常同時用好幾種平行方式（例如機器內 TP、機器間 PP、外層 DP），各自切的東西不同。",
    cols: ["切什麼", "每張卡存", "通訊", "通訊頻率", "適合"],
    rows: [
      { term: "dp", cells: ["資料（batch）", "完整模型（FSDP：1/N）", "all-reduce 梯度（FSDP 加 all-gather）", "每步一次（FSDP 每層）", "最外層，擴展到大量 GPU"] },
      { term: "tp", cells: ["每層的矩陣", "每層的一部分", "all-reduce", "每層兩次", "同一台機器（NVLink）"] },
      { term: "pp", cells: ["層（依序分段）", "一部分的層", "傳一層的輸出", "每個 micro-batch", "跨機器、很多層的模型"] },
      { term: "ep", cells: ["MoE 的 expert", "一部分的 expert", "all-to-all", "每個 MoE 層兩次", "大型 MoE"] },
      { term: "cp", cells: ["序列（token）", "一段序列的 activation", "傳 K、V（ring）或 all-to-all", "每個 attention 層", "超長 context"] },
    ],
  },
  {
    id: "train-stages", title: "訓練的各個階段", cat: "訓練",
    intro: "一個聊天模型通常依序經過預訓練、SFT、偏好或強化學習；蒸餾可以出現在任何階段。",
    cols: ["資料", "目標", "同時需要的模型", "相對成本"],
    rows: [
      { term: "ce-loss", name: "預訓練", cells: ["數兆 token 的網路文字、程式、書", "預測下一個 token", "1 個", "最高"] },
      { term: "sft", cells: ["數萬到數百萬筆問答", "模仿好的回答", "1 個", "低"] },
      { term: "rlhf", cells: ["人類偏好比較 + prompt", "最大化 reward，不偏離參考模型", "policy、參考、reward、value", "高"] },
      { term: "dpo", cells: ["好 / 壞回答配對", "提高好回答相對於壞回答的機率", "policy、參考", "低"] },
      { term: "grpo", cells: ["可驗證答案的題目", "比同組平均更好的回答", "policy、參考（加上驗證器）", "中到高（要大量生成）"] },
      { term: "distillation", cells: ["teacher 的輸出或 logits", "模仿 teacher 的分布", "teacher、student", "依 teacher 而定"] },
    ],
  },
  {
    id: "finetune", title: "微調方法：全量、LoRA、QLoRA、DoRA、aLoRA", cat: "微調", diagram: "lora",
    intro: "差別在訓練哪些參數、原始權重用什麼精度放、推論時怎麼用。記憶體以 7B 模型、BF16 為例的大略數字。",
    cols: ["訓練的參數", "原始權重", "訓練記憶體（7B）", "推論時", "切換 adapter"],
    rows: [
      { name: "全量微調", cells: ["全部", "BF16，會更新", "約 112 GB 以上", "就是新模型", "要換整個模型"] },
      { term: "lora", cells: ["$A$、$B$（< 1%）", "BF16，凍結", "約 16–20 GB", "可合併，或掛多個 adapter", "快"] },
      { term: "qlora", cells: ["$A$、$B$", "NF4，凍結", "約 6–10 GB", "合併前要處理量化", "快"] },
      { term: "dora", cells: ["$A$、$B$ + 每欄的長度 $m$", "BF16，凍結", "比 LoRA 稍多", "可合併", "快"] },
      { term: "alora", cells: ["$A$、$B$（觸發後才生效）", "BF16，凍結", "同 LoRA", "觸發前的 KV cache 共用", "最快，不用重新 prefill"] },
    ],
  },
  {
    id: "quant-methods", title: "量化方法：GPTQ、AWQ、bitsandbytes、FP8、GGUF…", cat: "量化", diagram: "quant",
    intro: "位元數是平均每個權重佔幾 bit（含 scale）。「校正資料」指量化時要不要先讓模型讀一段文字。",
    cols: ["平均位元", "activation", "要校正資料？", "分組", "主要用在"],
    rows: [
      { term: "gptq", cells: ["2–8（常見 4.1–4.3）", "16-bit", "要", "128 個一組", "vLLM、ExLlama、Transformers"] },
      { term: "awq", cells: ["4.1–4.3", "16-bit", "要", "128 個一組", "vLLM、SGLang、TGI"] },
      { term: "bnb-int8", cells: ["8", "INT8 + FP16 outlier", "不用", "每列、每欄", "Transformers（bitsandbytes）"] },
      { term: "nf4", cells: ["4.1–4.5", "16-bit", "不用", "64 個一組", "Transformers、QLoRA"] },
      { term: "fp8", cells: ["8", "FP8", "不用或很少", "per-tensor 或 128×128", "H100 以上的 vLLM、SGLang、TensorRT-LLM"] },
      { term: "smoothquant", cells: ["8", "INT8", "要", "每個通道", "TensorRT-LLM、llm-compressor"] },
      { term: "mxfp4", cells: ["4.25", "16 / 8-bit", "不用", "32 個一組", "gpt-oss、Blackwell"] },
      { term: "nvfp4", cells: ["4.5", "FP4 / FP8", "少量", "16 個一組", "Blackwell、TensorRT-LLM"] },
      { term: "gguf-legacy", cells: ["4.5（Q4_0）– 8.5（Q8_0）", "依執行環境", "不用", "32 個一組", "llama.cpp、Ollama"] },
      { term: "kquant", cells: ["2.6（Q2_K）– 6.6（Q6_K）", "依執行環境", "可選（imatrix）", "256 個一組，內含 8–16 個小 block", "llama.cpp、Ollama、LM Studio"] },
      { term: "iquant", cells: ["1.6（IQ1_S）– 4.5（IQ4_NL）", "依執行環境", "建議（imatrix）", "256 個一組，向量查表", "llama.cpp"] },
      { term: "qat", cells: ["依目標格式", "依目標格式", "要重新訓練", "依目標格式", "Gemma 3 QAT、gpt-oss、Kimi K2 Thinking"] },
    ],
  },
  {
    id: "vlm-connect", title: "影像怎麼接進語言模型", cat: "多模態",
    intro: "影像 encoder 輸出的 patch 特徵要變成語言模型能讀的 token，主要差別在 token 數量和接的位置。",
    cols: ["做法", "視覺 token 數", "接在哪裡", "代表"],
    rows: [
      { term: "projector", cells: ["MLP 直接投影每個 patch", "和 patch 數相同", "取代輸入序列裡的佔位 token", "LLaVA"] },
      { term: "pixel-shuffle", cells: ["相鄰 patch 接起來再投影", "1/4（或更少）", "同上", "InternVL、Idefics3、Llama 4"] },
      { term: "merger", cells: ["2×2 patch 合併後投影", "1/4", "同上", "Qwen2-VL / Qwen3-VL"] },
      { term: "resampler", cells: ["固定數量的 query 用 cross-attention 讀取", "固定（例如 64）", "同上", "BLIP-2、Flamingo、MiniCPM-V"] },
      { term: "cross-attention", cells: ["語言模型的部分層用 cross-attention 讀影像", "不佔輸入序列", "額外的 cross-attention 層", "Llama 3.2 Vision"] },
      { term: "early-fusion", cells: ["圖文 token 從預訓練就在同一段序列", "依設計", "同一個 Transformer", "Chameleon、Llama 4"] },
    ],
  },
];

export const COMPARISON_BY_ID = new Map(COMPARISONS.map(c => [c.id, c]));
/** 術語出現在哪些比較表 */
export const comparisonsFor = id => COMPARISONS.filter(c => c.rows.some(r => r.term === id));
