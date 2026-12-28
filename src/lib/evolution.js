/*
 * 比較表的「演進」：這些設計依序因為什麼問題而出現，以及目前的主流。
 *   steps：依時間排列；每一步 { term（術語 id，選填）, name（沒有 term 或要換名稱時）, year, why（因為什麼問題 → 怎麼解決）, main（目前主流） }
 *   now：一句話講目前的主流
 * 文字可以用 $...$ 寫 LaTeX；用詞照 tools/glossary-style.mjs（npm run check 會檢查）。
 */
const E = (term, name, year, why, main = false) => ({ ...(term ? { term } : {}), ...(name ? { name } : {}), year, why, ...(main ? { main: true } : {}) });
export const EVO = {
  "mtp-types": { steps: [
    E("speculative", null, "2022–2023", "decode 一步只出一個 token → 用小模型先猜、大模型驗證，但要另外準備小模型"),
    E("eagle1", null, "2024", "獨立的小模型猜不準 → 讀大模型的 hidden 來猜，但要在模型訓練完之後另外訓練"),
    E(null, "平行 head", "2024", "只預測下一個 token 的訓練訊號太短 → 訓練時同時預測後面 4 個（Meta）"),
    E("mtp", "逐級 MTP", "2024", "平行 head 看不到前一個 token → 改成一級接一級，和主模型一起訓練（DeepSeek-V3）", true),
    E("mtp", "重複同一層", "2025", "每多猜一步就要多一個模組 → 同一個 MTP block 重複使用（Qwen3-Next）"),
  ], now: "許多開放權重的大型 MoE 模型直接附 1–3 個 MTP 模組，vLLM、SGLang 可以拿來做推測解碼。" },

  "attn-range": { steps: [
    E("global-attention", "Full attention", "2017", "Transformer 的原始設計：每個 token 都能看到全部前文，但計算量是 $O(T^2)$，KV cache 隨長度成長", true),
    E("static-sparse", null, "2019–2020", "長文的 $O(T^2)$ 太貴 → 只看附近、固定間隔和少數全域 token（Sparse Transformer、Longformer、BigBird）"),
    E("linear-attn", null, "2020", "想要每步固定成本 → 把前文壓成固定大小的狀態，但遠距離精確查找變弱"),
    E("reformer", "依內容或低秩近似（Reformer、Linformer、Performer）", "2020", "固定樣式不看內容 → 用雜湊分桶、壓縮位置、隨機特徵來近似 full attention；速度和品質都不夠好，沒有成為主流"),
    E("sliding", null, "2020–2023", "固定樣式太複雜、推論時 KV cache 仍在長 → 只留最近 $w$ 個 token（Mistral 7B），遠處靠疊層傳遞"),
    E("mla", null, "2024", "想保留 full attention 的能力又要小 KV cache → 把 K、V 壓成一個 latent（DeepSeek V2）", true),
    E(null, "Hybrid（混合）", "2024–2025", "純 sliding / linear 找不回遠處的細節 → 大部分層用便宜的方式，少數層保留 full（Gemma 2 / 3、Jamba、Qwen3-Next）", true),
    E("nsa", "動態稀疏（NSA、MoBA、DSA）", "2025", "固定樣式和內容無關，常挑不到真正需要的 token → 依內容挑區塊或 token（DeepSeek V3.2 的 DSA、GLM-5）", true),
    E("compressed-attn", "壓縮注意力（CSA / HCA、壓縮索引）", "2026", "1M token 的長文連稀疏 attention 的 KV cache 都太大、索引器本身也隨長度變貴 → 把舊 token 每幾個壓成一項，直接讀摘要（DeepSeek V4），或只拿摘要來挑區塊（騰訊 HY4）", true),
    E("ark", null, "2026", "層級 hybrid 的 full 層仍存全部 token → 改成按 token 分：重要的留在 KV cache，其餘壓進狀態"),
  ], now: "多數新模型是 Hybrid（sliding 或 linear attention 為主，少數 full 層）；DeepSeek V4、HY4 這類長文模型再加上壓縮，把舊 token 合成摘要來省 KV cache 或加快挑選。" },

  "head-alloc": { steps: [
    E("mha", null, "2017", "原始設計：每個 query head 一組 K、V，KV cache 最大"),
    E("mqa", null, "2019", "decode 每一步都要讀整個 KV cache，被記憶體頻寬卡住 → 所有 head 共用一組 K、V（PaLM、Falcon）"),
    E("gqa", null, "2023", "MQA 的品質下降、訓練較不穩 → 折衷成幾個 head 共用一組（Llama 2 70B 之後幾乎都用）", true),
    E("mla", null, "2024", "GQA 存的 KV 仍隨 KV head 數成長 → 壓成一個共用 latent，cache 更小、品質接近或超過 MHA（DeepSeek V2 / V3）", true),
    E("tpa", "TPA、GTA、GLA、MFA", "2025", "MLA 在 decode 時計算多、做 tensor parallel 時 latent 要複製到每張卡 → 各種新的折衷（外積分解、分組 latent、少 KV 多 Q）"),
  ], now: "GQA 是預設；DeepSeek、Kimi K2 這類大型 MoE 用 MLA。" },

  "head-level": { steps: [
    E("mha", "所有 head 做一樣的事", "2017", "原始設計：每個 head 的結構、計算量和 KV cache 都一樣"),
    E(null, "發現 head 分工不同", "2019", "分析發現很多 head 可以剪掉，只有少數 head 負責找回遠處的資訊"),
    E("attention-sink", null, "2023", "StreamingLLM 發現 head 不想看任何 token 時，會把注意力倒在第一個 token → 乾脆給它一個專門的位置", true),
    E("duo-attn", "DuoAttention、MoH、Hymba、DIFF", "2024", "既然 head 分工不同 → 有的只存最近的 KV（DuoAttention）、依 token 選 head（MoH）、和 SSM head 並排（Hymba）、兩張分布相減去雜訊（DIFF）"),
  ], now: "learned attention sink（gpt-oss、DeepSeek V4）已經進到主流模型；其他做法多半還在研究或特定長文推論場景。" },

  "linear-family": { steps: [
    E("linear-attn", null, "2020", "softmax attention 是 $O(T^2)$ → 拿掉 softmax，前文累加成固定大小的狀態；但永遠不會忘，狀態越塞越亂"),
    E("retnet", "RetNet、Lightning", "2023", "需要遺忘 → 每個 head 用固定比例衰減舊記憶"),
    E("mamba", "Mamba、GLA", "2023", "固定衰減不管內容 → 由輸入決定忘多少（selective SSM、data-dependent gate）"),
    E("mamba2", null, "2024", "逐通道的 SSM 很難用 Tensor Core → 每個 head 簡化成一個純量，改用矩陣乘法分塊計算"),
    E("deltanet", null, "2024", "累加寫入會讓同一個 key 的新舊資訊混在一起 → delta rule：先讀出舊值再改寫"),
    E("gdn", null, "2024–2025", "DeltaNet 不會整體遺忘、gate 又不會精確改寫 → 兩者結合（Qwen3-Next、Qwen3.5）", true),
    E("kda", "KDA、RWKV-7", "2025", "每個 head 一個衰減值太粗 → 逐通道的 gate + delta rule（Kimi Linear）", true),
    E("gdp", null, "2025–2026", "一個 token 只能沿一個方向改寫，追蹤複雜的狀態不夠用 → 每個 token 更新好幾次（NemoChonk、Dory2.0）"),
    E("test-time-memory", "TTT、Titans", "2024–2025", "線性的狀態裝不下複雜的內容 → 把狀態換成小網路，讀的時候用梯度更新（研究階段）"),
    E("log-linear", null, "2025", "單一狀態裝不下很長的前文 → 改成 $\\log T$ 個狀態，近的細、遠的粗（研究階段）"),
  ], now: "Gated DeltaNet / KDA 和少數 full attention 層混合（約 3:1）是目前的主流 hybrid 做法。" },

  "gen-methods": { steps: [
    E("autoregressive", null, "2018", "GPT：一次預測下一個 token，接回輸入再預測；簡單、能用 KV cache", true),
    E("speculative", null, "2022–2023", "decode 一步只出一個 token，被記憶體頻寬卡住 → 小模型先猜幾個，大模型一次驗證，輸出不變", true),
    E("mtp", null, "2024", "外掛草稿模型要另外訓練、部署 → 在模型裡多加預測後面幾個 token 的頭，訓練時也多了訊號（DeepSeek V3）", true),
    E("reasoning", null, "2024–2025", "難題一步答不出來 → 先產生一大段思考再回答（o1、DeepSeek R1）", true),
    E("diffusion-lm", null, "2025", "自回歸天生只能一個一個產生 → 像影像 diffusion 一樣同時填好幾個空格"),
    E("looped", null, "2025", "想加深計算又不增加參數 → 同一組 layer 重複跑好幾圈"),
  ], now: "自回歸 + reasoning 是主流，推論時幾乎都搭配 speculative decoding 或 MTP；diffusion 和 looped 還在追趕。" },

  "serving-tech": { steps: [
    E(null, "靜態 batching", "2020", "早期的做法：湊滿一批一起跑，最長的請求跑完整批才結束"),
    E("flash-attention", null, "2022", "attention 的分數表一直在 HBM 和晶片之間搬 → 分塊在 SRAM 裡算完", true),
    E("continuous-batching", null, "2022", "短請求做完後位置空著等長請求 → 每一步都可以換人進出（Orca）", true),
    E("paged-attention", null, "2023", "KV cache 要預留最大長度，大部分浪費 → 像作業系統的分頁一樣分塊配置（vLLM）", true),
    E("chunked-prefill", null, "2023", "一個長 prompt 的 prefill 會卡住所有人的 decode → 切成小塊和 decode 一起排", true),
    E("prefix-caching", null, "2023–2024", "system prompt、多輪對話的開頭一直重算 → 相同的開頭直接重用 KV cache（SGLang RadixAttention）", true),
    E("pd-disagg", null, "2024", "prefill 吃算力、decode 吃頻寬，放在一起互相干擾 → 分到不同的機器"),
    E("kv-offload", null, "2024", "GPU 放不下所有快取 → 移到 CPU 記憶體或 SSD，需要時再讀回（Mooncake、LMCache）"),
  ], now: "vLLM、SGLang 預設都開 continuous batching、PagedAttention、FlashAttention、prefix caching 和 chunked prefill；大型線上服務再加 PD 分離和 KV offload。" },

  "kv-eviction": { steps: [
    E("sliding", "訓練進模型的 sliding window", "2020–2023", "KV cache 隨長度成長 → 訓練時就只看最近 $w$ 個（Longformer、Mistral 7B），但要重新訓練"),
    E("h2o", "H2O、Scissorhands", "2023", "想直接套在現成模型上 → 依 attention 分數留下重要的 token，其餘丟掉"),
    E("streaming-llm", null, "2023", "只留最近視窗會讓輸出崩壞 → 發現 attention sink，保留開頭幾個 token 就能一直生成", true),
    E("snapkv", null, "2024", "decode 時每一步算分數太貴，也和 FlashAttention 不相容 → prefill 結束時依問題挑一次 prompt 的重點", true),
    E("pyramidkv", "PyramidKV、Ada-KV", "2024", "每層、每個 head 需要的量不一樣 → 依層、依 head 分配預算"),
    E("quest", null, "2024", "丟掉的 token 之後可能又需要 → 全部保留，每一步只讀相關的頁"),
    E("duo-attn", null, "2024", "只有少數 head 需要遠處的資訊 → 這些 head 留完整 cache，其他 head 只留開頭和最近"),
    E("dsa", "訓練進模型的稀疏 attention（NSA、DSA）", "2025", "推論時才刪的方法容易漏掉重要資訊 → 讓模型自己學會挑哪些 token", true),
    E("rkv", null, "2025", "推理模型的思考一再重複，重要性分數會把預算花在副本上 → 重複的 token 扣分"),
    E("dms", null, "2025", "人訂的規則在高壓縮率時掉分 → 短暫訓練，讓每個 head 自己決定，並延遲刪除"),
    E("future-kv", null, "2025–2026", "過去的 attention 不代表未來 → 估計之後的 query 會用到誰（Expected Attention、LORE-KV）"),
    E("kv-mixed-quant", null, "2026", "淘汰和量化分開做不是最好 → 合成同一個位元分配問題，0 bit 就是淘汰（RDKV、BreadthKV）"),
  ], now: "主流推論引擎預設保留完整 KV cache；長文模型多半在訓練時就用 sliding、稀疏或壓縮 attention。推論時才套用的淘汰方法（SnapKV 這類）主要用在記憶體非常有限的長文工作。" },

  "kv-storage": { steps: [
    E(null, "連續配置、做完就釋放", "2020–2022", "早期的做法：每個請求預留最大長度的連續空間，結束後全部釋放"),
    E("paged-attention", null, "2023", "預留的空間大多浪費 → 分成 block 按需配置（vLLM）", true),
    E("kv-preemption", null, "2023", "按需配置可能途中不夠用 → 先暫停部分請求，swap 到 CPU 或之後重算", true),
    E("prefix-caching", null, "2023–2024", "相同的開頭一直重算 → 做完的 KV 先不釋放，留給相同開頭的請求重用（SGLang RadixAttention）", true),
    E("prefix-cache-eviction", null, "2024", "快取遲早會滿 → 只回收沒人用的 block，依 LRU、從樹葉開始淘汰", true),
    E("kv-offload", null, "2024", "GPU 留不久 → 淘汰的 KV 搬到 CPU 記憶體、SSD 或分散式儲存（Mooncake、LMCache）"),
    E("cache-aware-routing", null, "2024–2025", "很多台機器各有各的快取，隨便分配就命中不了 → router 依命中長度和負載挑機器"),
    E("kv-tier-policy", null, "2025", "搬移的時機影響很大 → write-through / write-back、只寫熱門前綴、排隊時先 prefetch（SGLang HiCache）"),
    E("pic-cache", null, "2024–2025", "RAG 的文件順序一變，prefix 就全部失效 → 各段分開算好，拼接後修正少數 token（CacheBlend、EPIC）"),
    E("kv-pool", null, "2024–2026", "每台各存一份，又多又重複 → 整個叢集共用一個 KV 池（Mooncake、LMCache），並嘗試用 CXL 取代網路"),
    E("kv-isolation", null, "2025", "共用快取的時間差會洩漏別人的 prompt → 依租戶加 salt 隔離"),
    E("kv-ttl", null, "2025–2026", "agent 等工具時 KV 被擠掉，每輪都重算 → 設定存活時間、預測何時回來（Continuum、TripleKV）"),
  ], now: "vLLM、SGLang 預設使用 PagedAttention、prefix caching 和 LRU 淘汰；大型服務再加上多層 KV 儲存和 cache-aware routing，讓多輪對話和 agent 盡量不必重新 prefill。" },

  "parallelism": { steps: [
    E("dp", null, "2012 以前", "最直接的擴展：每張卡一份完整模型，各自讀不同的資料，最後平均梯度"),
    E("pp", null, "2018", "模型大到一張卡放不下 → 依層切成幾段，接力計算（GPipe）"),
    E("tp", null, "2019", "單層的矩陣也太大 → 把每層的矩陣切到同一台機器的幾張卡上（Megatron-LM）", true),
    E("dp", "ZeRO / FSDP", "2019–2021", "DP 每張卡都存完整的 optimizer 狀態，非常浪費 → 參數、梯度、optimizer 狀態也切開，用到時再收集", true),
    E("ep", null, "2020–2021", "MoE 的 expert 太多 → 把 expert 分到不同卡上，token 用 all-to-all 送過去（GShard、Switch）", true),
    E("cp", null, "2023", "超長 context 的 activation 放不下 → 依序列切開，attention 時交換 K、V（Ring Attention、Ulysses）", true),
  ], now: "大型訓練同時用好幾種：機器內 TP 或 EP、跨機器 PP、最外層 FSDP / DP，長文再加 CP。" },

  "train-stages": { steps: [
    E("ce-loss", "預訓練", "2018", "GPT、BERT：用大量文字學預測下一個 token，學到語言和知識，但只會續寫", true),
    E("sft", null, "2021–2022", "預訓練模型不會照指令回答 → 用問答資料教它回答的格式（FLAN、InstructGPT）", true),
    E("rlhf", null, "2022", "SFT 只能模仿，很難表達「哪個回答比較好」→ 人類比較兩個回答，訓練 reward model 再用 RL（InstructGPT、ChatGPT）"),
    E("dpo", null, "2023", "RLHF 要同時跑 4 個模型、很不穩定 → 直接用好 / 壞配對算 loss，不用 reward model", true),
    E("grpo", null, "2024–2025", "數學、程式有標準答案，可以直接驗證 → 同一題生成多個回答互相比較，不用 value model（DeepSeekMath、R1）", true),
    E("distillation", null, "2015 / 2025", "小模型自己 RL 效果有限 → 直接學大模型的輸出或思考過程（R1 distill、Qwen3 小模型）", true),
  ], now: "預訓練 → SFT → 偏好學習（DPO 或 RLHF）+ 可驗證獎勵的 RL（GRPO 類）；小模型多半從大模型蒸餾。" },

  "finetune": { steps: [
    E(null, "全量微調", "—", "最直接：所有參數都更新，但要存完整的梯度和 optimizer 狀態，每個任務一整份模型"),
    E("lora", null, "2021", "全量太貴、每個任務一份模型太占空間 → 凍結原權重，只訓練一對低秩矩陣", true),
    E("qlora", null, "2023", "BF16 的原權重放不進消費級 GPU → 原權重量化成 NF4 再接 LoRA", true),
    E("dora", null, "2024", "LoRA 的方向和大小一起改，學法和全量微調不同 → 拆成方向（LoRA）和長度（每欄一個 $m$）"),
    E("alora", null, "2025", "切換 adapter 時前面的 KV cache 不能共用、要重新 prefill → adapter 只在觸發點之後生效"),
  ], now: "LoRA / QLoRA 是主流；全量微調留給有大量資料和算力的情況。" },

  "quant-methods": { steps: [
    E("bnb-int8", null, "2022", "大模型的 activation 有少數極大的 outlier，簡單的 INT8 會壞掉 → outlier 用 FP16 另外算（LLM.int8()）"),
    E("gptq", null, "2022", "想壓到 4-bit → 逐欄量化，用二階資訊把誤差補到還沒量化的欄", true),
    E("smoothquant", null, "2022", "activation 也想用 INT8 → 把 activation 的 outlier 縮放到權重上"),
    E("gguf-legacy", "GGUF Q4_0 → K-quant → I-quant", "2023–2024", "想在 CPU、Mac 上跑 → 簡單分組量化；再改成兩層 scale（K-quant）、向量查表（I-quant）讓低位元品質更好", true),
    E("nf4", null, "2023", "QLoRA 需要不用校正資料的 4-bit → 依常態分布設計 16 個值"),
    E("awq", null, "2023", "GPTQ 可能過度貼合校正資料 → 只保護 activation 大的重要通道", true),
    E("hadamard", "Hadamard rotation（QuaRot / SpinQuant）", "2024", "SmoothQuant 只到 8-bit，4-bit 的 activation 仍被 outlier 撐大刻度 → 先乘正交的 Hadamard 矩陣，把 outlier 平均分到所有通道（QuaRot 用隨機的，SpinQuant 改成學出來）"),
    E("fp8", null, "2022–2024", "H100 原生支援 FP8 → 權重和 activation 都用 8 位浮點，幾乎不掉分（DeepSeek V3 連訓練都用）", true),
    E("qat", null, "2024–2025", "訓練後量化在 4-bit 仍會掉分 → 訓練時就模擬量化（Gemma 3 QAT、gpt-oss）"),
    E("mxfp4", "MXFP4 / NVFP4", "2025", "Blackwell 原生支援 4 位浮點 → 小分組 + 共用 scale 的 FP4（gpt-oss、TensorRT-LLM）", true),
  ], now: "GPU 服務：H100 用 FP8、Blackwell 用 NVFP4 / MXFP4，也常見 AWQ / GPTQ 的 INT4；本機推論用 GGUF 的 K-quant / I-quant。" },

  "vlm-connect": { steps: [
    E("resampler", "Cross-attention + resampler", "2022", "Flamingo：凍結的語言模型加 cross-attention 層讀影像，用固定數量的 query 壓縮 patch"),
    E("resampler", "Q-Former", "2023", "BLIP-2：固定 32 個 query 讀影像，token 少、可以接任何凍結的語言模型"),
    E("projector", null, "2023", "固定 query 會丟掉細節 → LLaVA 直接用 MLP 投影每個 patch，簡單又好", true),
    E("merger", "Pixel shuffle / 2×2 merger", "2024", "高解析度影像的 patch 太多 → 相鄰 patch 合併成一個 token（InternVL、Qwen2-VL）", true),
    E("cross-attention", null, "2024", "不想讓影像 token 佔滿序列、也不想動到文字能力 → 只加 cross-attention 層（Llama 3.2 Vision）"),
    E("early-fusion", null, "2024–2025", "後接的影像能力有上限 → 從預訓練就讓圖文 token 在同一段序列（Chameleon、Llama 4）", true),
  ], now: "ViT + 2×2 合併 + MLP projector 是主流（Qwen3-VL、InternVL）；越來越多模型從預訓練就原生多模態。" },

  "dtypes": { steps: [
    E("fp32", null, "—", "早期深度學習的預設，範圍和精度都夠，但大又慢"),
    E("fp16", null, "2017", "FP32 太慢、太大 → 混合精度：用 FP16 計算，FP32 保存主權重；但範圍太小，要 loss scaling"),
    E("bf16", null, "2018–2020", "FP16 容易溢位 → 保留 FP32 的 8 位指數、犧牲尾數（TPU、A100）", true),
    E("int-dtype", "INT8 / INT4", "2022–2023", "推論時權重太大、讀權重太慢 → 整數 + scale 存權重（GPTQ、AWQ）", true),
    E("fp8", null, "2022", "訓練和推論都想再省一半 → H100 原生支援 FP8（E4M3 / E5M2）", true),
    E("fp4", null, "2025", "INT4 的等距刻度不適合常態分布的權重 → Blackwell 原生支援 FP4，搭配小分組 scale", true),
    E("ternary", "三元、1-bit", "2023–2026", "4 bit 還是放不進小裝置 → 從訓練開始就只用 −1、0、+1（BitNet），推論引擎加上對應的格式"),
  ], now: "BF16 訓練和發布；推論用 FP8 或 4-bit（INT4、FP4）；FP32 只留給 optimizer 主權重和累加。" },

  "ggml-types": { steps: [
    E("gguf-legacy", "Q4_0、Q4_1、Q8_0", "2023", "想在 CPU 和 Mac 上跑 LLaMA → 每 32 個權重共用一個 scale"),
    E("kquant", null, "2023", "scale 佔太多空間，低位元誤差大 → 256 個一組，連 scale 也量化，並依重要程度混用", true),
    E("iquant", null, "2024", "3 bit 以下逐個四捨五入誤差太大 → 幾個權重一起查表，搭配 imatrix"),
    E("ternary", "TQ1_0、TQ2_0", "2024", "BitNet 這類三元模型沒有合適的格式 → 5 個權重擠進 1 byte"),
    E("mxfp4", null, "2025", "gpt-oss 直接發布 MXFP4 權重 → 加入同樣的型別，不用重新量化"),
    E("ggml-lowbit", "NVFP4、Q1_0、Q2_0、PTQ1_0", "2026", "GPU 原生的 FP4 和 1-bit 模型越來越多 → 直接加入對應的格式"),
  ], now: "一般使用選 Q4_K_M 或 Q5_K_M，記憶體不夠時用 IQ 系列加 imatrix；MXFP4、三元和 1-bit 用在原本就這樣訓練的模型。" },

  "model-formats": { steps: [
    E("pytorch-pickle", null, "2017", "PyTorch 預設用 pickle 存：方便，但載入時會執行檔案裡的程式碼"),
    E("onnx", null, "2017", "訓練框架和部署環境不同 → 存成跨框架的計算圖"),
    E("trt-engine", null, "2017–2023", "想在 NVIDIA GPU 上最快 → 預先編譯成綁定 GPU 型號的 engine（TensorRT、TensorRT-LLM）"),
    E("safetensors", null, "2022", "pickle 不安全、不能 mmap → 只有 JSON header + 原始資料，載入快又安全", true),
    E("gguf-format", null, "2023", "GGML 格式沒有完整 metadata、一改版就不相容 → GGUF 把架構、tokenizer 和量化資訊都放進同一個檔案", true),
  ], now: "safetensors 是 Hugging Face 生態系的標準；本機推論用 GGUF。" },

  "ffn-types": { steps: [
    E("ffn", "FFN + ReLU", "2017", "Attention 只做加權平均 → 每層加一個放大 4 倍的兩層網路，提供非線性（原始 Transformer）"),
    E("activation-fn", "GELU", "2018", "ReLU 負的一側沒有梯度 → 換成平滑的曲線（GPT、BERT）"),
    E("glu", null, "2020–2023", "每個神經元只有一條路，不能依內容調整 → 多一個投影當 gate，品質更好（PaLM、Llama）", true),
    E("moe", null, "2021–2024", "Dense FFN 要變大，計算就跟著變大 → 換成很多個 expert，每個 token 只用幾個（Switch、Mixtral、DeepSeek）", true),
    E("relu2", null, "2021–2025", "gate 要多一個矩陣 → 平方讓神經元自己當 gate，還保留稀疏性（Primer、Nemotron）"),
    E("memory-layer", null, "2024", "要記住更多事實，但不想增加計算 → 百萬組 key 和 value，每次只查幾組（研究階段）"),
    E("situ", null, "2026", "SwiGLU 的輸出沒有上限，偶爾出現極端值 → 用 $\\tanh$ 限制（Kimi K3）"),
  ], now: "SwiGLU 是 dense FFN 和 expert 的標準做法；大型模型多半再換成 MoE。" },

  "residual-types": { steps: [
    E("highway", null, "2015", "網路超過幾十層就很難訓練 → 用 gate 控制資訊直接通過的比例"),
    E("residual", null, "2015", "gate 多了參數，也可能把捷徑關掉 → 直接相加（ResNet，之後 Transformer 沿用）", true),
    E("stochastic-depth", null, "2016–2019", "上千層的訓練很慢，也容易 overfitting → 訓練時隨機跳過幾層（Stochastic Depth、LayerDrop）"),
    E("residual-scaling", null, "2020–2021", "很深的 Transformer 一開始就不穩定 → 分支乘上從 0 或很小開始的倍率（ReZero、LayerScale）"),
    E("denseformer", "DenseFormer、Value Residual", "2024", "早期的資訊到深層已經被稀釋 → 讓後面的層直接讀前面的輸出"),
    E("hyper-conn", null, "2024", "只有一條 stream，而且比重固定 → 加寬成幾條，讀寫的權重都用學的"),
    E("mhc", null, "2025–2026", "混合矩陣沒有限制，模型變大時不穩定 → 限制列和欄的總和（DeepSeek V4）"),
    E("attnres", null, "2026", "固定的比重不看內容 → 沿著深度做 attention，依內容挑選前面的區塊（Kimi K3）"),
    E("gr", null, "2026", "混合矩陣增加讀寫又幫助不大 → 拿掉它，改用逐元素的 gate 讀取（Qwen4）"),
  ], now: "多數模型仍用單一 residual；2026 年的大型新模型開始改用 mHC、Attention Residuals 或 Gated Residual，還沒有統一的做法。" },

  "norm-types": { steps: [
    E(null, "BatchNorm", "2015", "影像 CNN：深層網路每層輸入的分布一直變，很難訓練 → 對 batch 裡同一個通道算平均和變異數"),
    E("layernorm", null, "2016", "序列長度不一、生成時一次只有一個 token，batch 統計不可靠 → 改成對每個 token 自己的 hidden 維度算；Transformer、BERT、GPT-2 都用"),
    E("rmsnorm", null, "2019", "發現「減平均」對效果幫助不大 → 只除以均方根，少一次統計、沒有 $\\beta$（T5、Llama 之後成為主流）", true),
    E("qknorm", null, "2023", "模型變大後 attention 分數會爆大、loss spike → 在 attention 裡對 q、k 再 norm 一次（ViT-22B，之後 OLMo 2、Qwen3、Gemma 3）", true),
    E("rmsnorm", "RMSNorm（1 + γ）", "2024", "weight decay 會把 $\\gamma$ 拉向 0 → 改存 $\\gamma-1$，拉向 0 時增益回到 1（Gemma、Qwen3-Next）", true),
    E("dyt", null, "2025", "norm 需要看整個向量才能算，不好融合 → 用逐元素的 tanh 取代，不做任何統計"),
  ], now: "RMSNorm（多半配 QK-Norm）是新 decoder 的標準；LayerNorm 留在 BERT 類和影像 encoder。" },

  "norm-placement": { steps: [
    E("prepost", "Post-LN", "2017", "原始 Transformer：加完 residual 再 norm；深層時梯度不穩，要 warmup"),
    E("prepost", "Pre-LN", "2019–2020", "Post-LN 很難訓練深層模型 → 把 norm 移到 block 前面，residual 路徑只有加法（GPT-2 之後幾乎都用）", true),
    E("prepost", "Sandwich", "2021", "Pre-LN 的 block 輸出可能很大，混合精度時溢位 → block 輸出再 norm 一次（CogView、NormFormer，之後 Gemma 2 / 3 / 4）", true),
    E("prepost", "DeepNorm", "2022", "想保留 Post-LN 的品質又能訓練上千層 → 放大 residual、縮小初始化（DeepNet）"),
    E("prepost", "輸出端 Norm", "2024", "Pre-LN 的 residual 越加越大、偶爾 loss spike → 只 norm block 的輸出（OLMo 2）"),
    E("mhc", "Hyper-Connections / mHC / GR", "2025–2026", "單一 residual stream 容量有限 → 加寬成好幾條，用學到的權重或 gate 讀寫，同時取代 pre-norm（DeepSeek V4 的 mHC、Qwen4 的 GR）"),
  ], now: "Pre-LN + final norm 仍是最常見的；Gemma 用 Sandwich；多條 residual stream 是正在擴散的新方向。" },

  "sampling-methods": { steps: [
    E("greedy", "Greedy / Beam search", "2014–2016", "翻譯、摘要追求最可能的一句 → 每次選最高的，或同時保留幾條候選"),
    E("temperature", null, "—", "greedy / beam 用在開放式生成會重複又乏味 → 照機率隨機取樣，用 $\\tau$ 調整平穩或多樣", true),
    E("top-k", null, "2018", "從全部 token 取樣偶爾選到離譜的字 → 只留最高的 $k$ 個"),
    E("top-p", null, "2019", "$k$ 固定，不會隨模型有沒有把握調整 → 留下累積機率到 $p$ 的最小集合（nucleus sampling）", true),
    E("rep-penalty", null, "2019", "長文仍會重複同樣的詞 → 降低出現過的 token 的分數（CTRL）"),
    E("mirostat", null, "2020", "固定的 top-k / top-p 寫長文會越寫越無聊或越寫越亂 → 設定目標意外程度，用回饋調整門檻"),
    E("typical-p", null, "2022", "人寫的字很少每個都是最可能的那個 → 只留意外程度接近平均的 token"),
    E("constrained-decoding", null, "2023–2024", "工具呼叫、JSON 偶爾格式錯誤，程式讀不了 → 依 schema / 文法遮掉不合法的 token（Outlines、XGrammar、structured outputs）", true),
    E("min-p", null, "2023–2024", "高 temperature 時 top-p 仍會放進很多不通順的 token → 門檻跟著最高機率調整", true),
    E("dry", null, "2024", "單字的重複懲罰連常用字和人名一起壓低 → 只懲罰會延續重複片段的 token"),
    E("xtc", null, "2024", "創作時總是用最老套的說法 → 偶爾剔除幾個最熱門的候選"),
    E("top-n-sigma", null, "2024", "高 temperature 會把大量雜訊 token 一起放大 → 用 logits 的標準差當門檻，不受 temperature 影響"),
  ], now: "temperature + top-p（常再加 top-k）最常見，推理模型常建議 temperature 0.6、top-p 0.95；本機推論常用 min-p，要給程式讀的輸出用 structured outputs。" },

  "kv-compress": { steps: [
    E("kv-quant", "FP8 / INT8 / INT4", "2023", "KV cache 比權重還大 → 直接降低精度，8-bit 幾乎沒有損失", true),
    E("kivi", null, "2024", "4-bit 以下被 outlier 拖垮 → K 逐通道、V 逐 token 分開量化"),
    E("mla", null, "2024", "只降低 bit 有極限 → 訓練時就把 K、V 壓到 latent（DeepSeek V2）", true),
    E("kv-lowrank", "低秩、跨層壓縮", "2024–2025", "現成的模型沒有 MLA → 訓練後再找出維度和層之間的冗餘（Palu、MiniCache、xKV）"),
    E("turboquant", null, "2025", "依資料調整分組很麻煩 → 先隨機旋轉，讓分布可以預測"),
    E("lossless-kv", null, "2026", "有損壓縮在長文任務可能突然失準 → 只壓 sign 和 exponent，逐 bit 還原"),
    E("fp4-kv", null, "2026", "解量化的時間吃掉省下的頻寬 → 用硬體認得的 FP4，格式和 kernel 一起設計"),
  ], now: "上線的服務多半用 FP8 / INT8 KV，搭配 GQA 或 MLA；FP4 KV 正在進入推論引擎，更低位元和無損壓縮仍以研究為主。" },

  "moe-serving": { steps: [
    E("ep", null, "2020–2021", "expert 太多，一張卡放不下 → 分散到各張 GPU（GShard）", true),
    E("moe-quant", null, "2023", "上兆參數需要好幾 TB → expert 壓到不到 1 bit（QMoE）"),
    E("expert-offload", null, "2024", "個人電腦放不下 → 只把常用的 expert 留在 GPU（MoE-Infinity、Fiddler、KTransformers）", true),
    E("eplb", null, "2024–2025", "熱門 expert 讓整組 GPU 等待 → 依流量複製並重新安排（DeepSeek）", true),
    E("expert-pruning", null, "2024–2025", "很多 expert 貢獻很小 → 整個刪掉或合併（NAEE、HC-SMoE、REAP）"),
    E("dynamic-k", "推論時跳過 expert", "2024–2026", "不是每個 token 都需要全部 $k$ 個 → 分數低的略過，再修正輸出的大小（RScale）"),
  ], now: "大型服務用 expert parallel 加 EPLB；個人電腦用 offload 加量化；刪減適合只需要特定領域的部署。" },

  "moe-routing": { steps: [
    E("moe-router", "Softmax → top-k", "2017", "Sparsely-Gated MoE：softmax 打分後選最高的幾個，所有 expert 互相競爭", true),
    E("moe-router", "Top-1（Switch）", "2021", "選 2 個以上的通訊和計算太多 → 每個 token 只送一個 expert"),
    E("group-routing", null, "2024", "expert 分散在很多機器，一個 token 可能送到太多台 → 先選幾組（幾台機器），再從組內選（DeepSeek V2）"),
    E("moe-router", "Sigmoid + bias", "2024", "softmax 讓 expert 彼此搶分數，又要靠 aux loss 平衡 → 每個 expert 各自 sigmoid，平衡改用只影響選擇的 bias（DeepSeek V3）", true),
    E("moe-router", "Sigmoid top-1", "2025", "Llama 4：配合 shared expert，每個 token 只選一個 routed expert，gate 先乘在輸入上"),
    E("moe-router", "√softplus", "2026", "DeepSeek V4：換成 $\\sqrt{\\mathrm{softplus}}$ 打分，其餘沿用 V3 的做法"),
    E("dynamic-k", null, "2024–2025", "每個 token 用一樣多的 expert 很浪費 → 空 expert 或門檻，讓數量跟著難度改變（AdaMoE、LongCat-Flash）"),
    E("routing-free", null, "2026", "集中的 router 不了解 expert 的內部 → 每個 expert 自己決定要不要啟用（研究階段）"),
  ], now: "sigmoid + bias（DeepSeek、Kimi、GLM、MiniMax）和 softmax top-k（Qwen、Mixtral）兩派並存。" },

  "moe-structure": { steps: [
    E("moe", "少量大 expert", "2017–2023", "GShard、Switch、Mixtral：幾個和 dense FFN 一樣大的 expert，選 1–2 個"),
    E("moe-layout", "交錯", "2020", "MoE 層的通訊和參數太多 → 每隔一層才放 MoE（GShard，之後 Llama 4 Maverick）"),
    E("fine-grained-moe", null, "2024", "expert 太大、組合太少，不夠專門 → 切成上百個小 expert、選更多個（DeepSeekMoE）", true),
    E("shared-expert", null, "2024", "每個 expert 都重複學通用知識 → 多一個每個 token 都跑的共用 expert（DeepSeekMoE、Qwen1.5-MoE）", true),
    E("moe-layout", "前幾層 dense", "2024", "最前面幾層的 router 很難訓練穩定 → 前幾層用一般 FFN（DeepSeek V2 / V3、GLM、Kimi K2）", true),
    E("latent-moe", null, "2025", "expert 越多、傳輸越貴 → 先投影到較小的 latent 維度再進 expert（Nemotron 3）"),
    E("scmoe", null, "2024–2025", "等 all-to-all 的時間太長 → expert 用前一層的結果提早開始，和計算重疊（LongCat-Flash）"),
    E("head-parallel", "Head Parallel、異質 expert、跨層共用", "2026", "傳輸量不固定、expert 大小一致、各層重複 → 分別改成固定切段、大小不同、所有層共用（研究階段）"),
  ], now: "細粒度 expert + shared expert + 前幾層 dense 是目前大型 MoE 的標準配置。" },

  "moe-balance": { steps: [
    E("aux-loss", null, "2017–2021", "router 容易只選少數 expert，其他閒置 → loss 加一項懲罰不平均（Switch Transformer、Mixtral）"),
    E("aux-free-balance", null, "2024", "aux loss 和主要 loss 互相拉扯、傷害品質 → 每個 expert 一個 bias，依負載調整，只影響選誰（DeepSeek V3）", true),
    E("aux-loss", "Global-batch aux loss", "2025", "每個 micro-batch 都要求平均，等於不准 expert 專門化 → 整個 global batch 加總後才計算（Qwen3）", true),
    E("eplb", null, "2024–2026", "訓練時平均，不代表上線後的流量也平均 → 推論時複製熱門 expert、重新安排位置（DeepSeek EPLB）"),
  ], now: "aux-free bias 是主流（DeepSeek、Kimi、GLM、MiniMax）；Qwen 系列用 global-batch aux loss。" },
};
