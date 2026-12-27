/*
 * 論文庫（?page=papers）的資料。
 *   RESEARCH：還在研究階段的方法（多半只有單篇論文、還沒有普及）。它們仍然是 glossary.js 的 TERMS，
 *             圖解和連結照常運作，只是列在論文庫，不列在術語百科的目錄。方法普及之後，把 id 從這裡刪掉就會回到術語百科。
 *   PAPERS：重點論文。P(arXiv id, 短名稱, 一句話定位, 相關術語)。只收錄和分類，不寫摘要；內容請讀者點到 arXiv 看。
 *           標題、日期、作者在 papersMeta.js，由 `node tools/paper-meta.mjs` 向 arXiv 取得，不要手改。
 *   LIBRARY：全部論文 = PAPERS + glossary.js 引用過的其他 arXiv 論文。每篇屬於哪個主題和分支寫在 paperMap.js。
 * 用詞照 tools/glossary-style.mjs（npm run check 會檢查）。
 */
import { TERMS, TERM_BY_ID } from "./glossary.js";
import { META } from "./papersMeta.js";
import { TOPICS, NAMES } from "./paperMap.js";

export const RESEARCH = new Set([
  "selective-attn", "mta", "gta", "gla-latent", "mfa", "tpa", "vha", "moh", "duo-attn", "hybrid-heads", "diff-attn",
  "reformer", "linformer", "performer", "dash", "kpool-indexer", "retnet", "ark", "log-linear", "hyena", "infini-attn", "test-time-memory",
  "ffn-memory", "memory-layer", "kan", "identity-expert", "hetero-moe", "global-experts", "peer", "moe-attention", "mod", "soft-moe",
  "multi-router", "expert-choice", "hash-routing", "dynamic-k", "routing-free", "scmoe", "head-parallel", "expert-pruning", "moe-quant",
  "upcycling", "routing-replay", "modular-moe", "lora-moe", "highway", "laurel", "denseformer", "value-residual", "dyt",
  "vattention", "pic-cache", "kv-ttl", "kv-isolation", "pyramidkv", "future-kv", "rkv", "dms", "kv-retrieval", "kv-merging", "cartridge",
  "kv-mixed-quant", "fp4-kv", "kv-lowrank", "kv-layer-merge", "lossless-kv", "layerwise-kv", "kv-restore", "cachegen", "kv-comm",
  "p-eagle", "lilicorr",
]);
export const isResearch = id => RESEARCH.has(id);
/** 術語百科的目錄只列這些 */
export const CORE_TERMS = TERMS.filter(t => !RESEARCH.has(t.id));
export const METHODS = TERMS.filter(t => RESEARCH.has(t.id));

const P = (id, name, one, terms = []) => ({ id, name, one, terms, ...META[id] });
export const PAPERS = [
  P("1409.0473", "Bahdanau Attention", "翻譯每個字時，自己回頭找原文裡相關的位置。", ["attention", "cross-attention"]),
  P("1508.07909", "BPE（subword）", "把少見的字拆成常見的片段，詞彙表就不會不夠用。", ["tokenizer"]),
  P("1706.03762", "Transformer", "只用 attention，不用 RNN，也能做好翻譯。", ["attention", "mha", "ffn", "abspos"]),
  P("1810.04805", "BERT", "把句子挖空讓模型填，學到可以重複使用的語言表示。", ["mlm"]),
  P("1910.10683", "T5", "把所有語言任務都改寫成「輸入文字、輸出文字」。", ["cross-attention", "mlm"]),
  P("2005.14165", "GPT-3", "模型夠大時，給幾個例子就能做新任務，不用微調。", ["autoregressive"]),
  P("2001.08361", "Scaling Laws", "模型的 loss 會隨參數、資料、計算量照 power law 下降。", ["scaling-laws"]),
  P("2203.15556", "Chinchilla", "同樣的算力，模型小一點、資料多一點，結果更好。", ["scaling-laws"]),
  P("2204.02311", "PaLM", "用 6144 顆 TPU 訓練 5400 億參數的 dense 模型。", ["parallel-block", "scaling-laws"]),
  P("2206.07682", "Emergent Abilities", "有些能力小模型完全沒有，大到某個程度才出現。", ["scaling-laws"]),
  P("2302.13971", "LLaMA", "只用公開資料，小模型也能追上大模型。", ["rmsnorm", "glu", "rope"]),
  P("2307.09288", "Llama 2", "公開預訓練模型，也公開聊天版本的對齊做法。", ["rlhf", "sft", "gqa"]),
  P("2310.06825", "Mistral 7B", "7B 的模型，超過 Llama 2 的 13B。", ["gqa", "sliding"]),
  P("2402.00838", "OLMo", "連訓練資料和訓練程式都公開的語言模型。"),
  P("2407.21783", "Llama 3", "405B 的 dense 模型，品質接近 GPT-4。", ["gqa", "rope-scaling", "scaling-laws"]),
  P("2412.15115", "Qwen2.5", "預訓練資料從 7 兆增加到 18 兆個 token。", ["sft", "gqa"]),
  P("2505.09388", "Qwen3", "同一個模型可以切換「先想再答」和「直接回答」。", ["reasoning", "moe", "qknorm"]),
  P("2412.19437", "DeepSeek-V3", "把 MLA、MoE、MTP、FP8 訓練全部放在一起。", ["mla", "aux-free-balance", "mtp", "fp8"]),
  P("2507.20534", "Kimi K2", "一兆參數的 MoE，重點放在 agent 能力。", ["moe", "muon", "qk-clip"]),
  P("2508.06471", "GLM-4.5", "同時針對 agent、推理和寫程式訓練的 MoE。", ["moe", "reasoning"]),
  P("2508.10925", "gpt-oss", "OpenAI 的開放權重推理模型：120B 和 20B。", ["mxfp4", "reasoning", "distillation"]),
  P("2602.15763", "GLM-5", "把重點從寫程式片段，移到完整的軟體工程任務。", ["dsa", "mla"]),
  P("2604.12374", "Nemotron 3 Super", "LatentMoE 加上 NVFP4 預訓練的混合模型。", ["latent-moe", "nvfp4", "mtp", "mamba2"]),
  P("2606.15007", "Nemotron 3 Ultra", "Mamba、attention 和 MoE 混合，連訓練資料和配方一起公開。", ["mamba2", "latent-moe", "nvfp4", "mtp"]),
  P("2606.19348", "DeepSeek-V4", "把一百萬 token 的 context 變成日常可用。", ["compressed-attn", "mhc", "muon"]),
  P("2607.24653", "Kimi K3", "2.8 兆參數，每個 token 啟用 1040 億。", ["kda", "attnres", "latent-moe"]),
  P("2101.00027", "The Pile", "22 種來源組成的 825 GiB 英文語料。"),
  P("2306.01116", "RefinedWeb", "好好過濾和去重，只用網頁資料也夠好。"),
  P("2406.17557", "FineWeb", "15 兆 token 的網頁資料集，每個處理步驟都有實驗。"),
  P("2306.11644", "phi-1", "用「教科書品質」的資料，小模型也能寫程式。"),
  P("2212.10560", "Self-Instruct", "讓模型自己出題、自己作答，再拿來訓練。", ["sft"]),
  P("2009.03300", "MMLU", "57 個科目的選擇題，測模型的知識有多廣。"),
  P("2310.06770", "SWE-bench", "給一個真實的 GitHub issue，看模型能不能修好。"),
  P("2307.03172", "Lost in the Middle", "關鍵資訊放在中間時，模型最容易漏掉。", ["attention"]),
  P("2404.06654", "RULER", "測出長 context 模型「實際」能用多長。"),
  P("2104.09864", "RoPE", "用旋轉角度表示位置，attention 自然只看相對距離。", ["rope", "partial-rope"]),
  P("2306.15595", "Position Interpolation", "把位置編號等比例縮小，context 就能拉長。", ["rope-scaling", "rope"]),
  P("2309.00071", "YaRN", "不用重新訓練，把 RoPE 模型的 context 拉長。", ["rope-scaling"]),
  P("1911.02150", "MQA", "所有 query head 共用一組 K、V，decode 快很多。", ["mqa", "gqa", "kvcache"]),
  P("2305.13245", "GQA", "幾個 head 共用一組 K、V，兼顧品質和速度。", ["gqa", "mqa", "mha"]),
  P("2405.04434", "DeepSeek-V2（MLA）", "把 K、V 壓成一個小向量存起來。", ["mla", "fine-grained-moe"]),
  P("2505.06708", "Gated Attention", "在 attention 輸出加一個 gate，attention sink 就消失了。", ["gated-attn", "attention-sink"]),
  P("1904.10509", "Sparse Transformer", "每個位置只看固定幾個位置，就能處理很長的序列。", ["static-sparse", "grad-checkpoint"]),
  P("2004.05150", "Longformer", "每個字看附近，少數重要位置看全部。", ["sliding", "global-attention", "static-sparse"]),
  P("2502.11089", "NSA", "稀疏 attention 直接從預訓練開始用，而且真的跑得快。", ["nsa", "dsa"]),
  P("2502.13189", "MoBA", "像 MoE 選 expert 一樣，選要看哪幾塊前文。", ["moba"]),
  P("2512.02556", "DeepSeek-V3.2（DSA）", "用很輕的索引器先挑 token，再做 attention。", ["dsa", "mla"]),
  P("2606.13392", "MiniMax Sparse Attention", "先替 KV 區塊打分，每組 head 各選自己要看的。", ["msa", "gqa"]),
  P("2612.07395", "MiniMax Sparse Attention 2", "稀疏 attention 的每一步都配合 GPU 重新設計。", ["msa", "mqa", "kv-offload"]),
  P("2006.16236", "Linear Attention", "換掉 softmax，attention 就能改寫成 RNN。", ["linear-attn"]),
  P("2406.06484", "DeltaNet", "讓 delta rule 可以沿著序列平行訓練。", ["deltanet", "gdn"]),
  P("2412.06464", "Gated DeltaNet", "寫入新記憶前，先擦掉同一個位置的舊內容。", ["gdn", "deltanet"]),
  P("2501.08313", "MiniMax-01", "用 Lightning Attention 訓練 456B 的模型。", ["lightning", "linear-attn"]),
  P("2510.26692", "Kimi Linear（KDA）", "大部分層用 linear attention，少數層保留 full attention。", ["kda", "gdn"]),
  P("2111.00396", "S4", "讓狀態空間模型真的算得動。", ["mamba"]),
  P("2305.13048", "RWKV", "訓練時像 Transformer，推論時像 RNN。", ["rwkv", "linear-attn"]),
  P("2312.00752", "Mamba", "讓狀態空間模型依輸入決定記住什麼。", ["mamba", "mamba2"]),
  P("2403.19887", "Jamba", "大規模的 Transformer、Mamba、MoE 混合模型。", ["mamba", "moe"]),
  P("2405.21060", "Mamba-2", "證明 SSM 和一種 linear attention 是同一件事。", ["mamba2", "linear-attn"]),
  P("2603.15569", "Mamba-3", "以推論效率為優先，重新設計 SSM。", ["mamba2", "gdn"]),
  P("2501.00663", "Titans", "推論時也會繼續學習的長期記憶。", ["test-time-memory"]),
  P("2310.01889", "Ring Attention", "多張 GPU 排成一圈，輪流傳遞 KV。", ["cp"]),
  P("1701.06538", "Sparsely-Gated MoE", "放很多個 expert，每次只叫幾個出來算。", ["moe", "moe-router", "aux-loss"]),
  P("2006.16668", "GShard", "標註怎麼切，編譯器自動把模型分到上千顆晶片。", ["moe", "ep", "moe-capacity"]),
  P("2101.03961", "Switch Transformer", "每個 token 只選一個 expert，MoE 變簡單又穩定。", ["moe", "moe-capacity"]),
  P("2202.08906", "ST-MoE", "MoE 訓練不穩、微調不好的原因和解法。", ["router-z-loss", "aux-loss"]),
  P("2401.04088", "Mixtral 8x7B", "每層 8 個 expert，每個 token 用 2 個。", ["moe", "moe-router"]),
  P("2401.06066", "DeepSeekMoE", "把 expert 切得更細，再留幾個大家共用的。", ["fine-grained-moe", "shared-expert"]),
  P("2409.02060", "OLMoE", "權重、資料、程式、訓練紀錄全部公開的 MoE。", ["moe", "fine-grained-moe"]),
  P("2510.11370", "Rollout Routing Replay", "RL 訓練 MoE 時，把推論選過的 expert 記下來重播。", ["routing-replay", "moe-router"]),
  P("1512.03385", "ResNet", "讓每一層只學「要改多少」，就能疊得很深。", ["residual"]),
  P("2409.19606", "Hyper-Connections", "把一條 residual 變成好幾條，讓模型自己學怎麼接。", ["hyper-conn", "mhc"]),
  P("2512.24880", "mHC", "限制 stream 混合的方式，讓 Hyper-Connections 能放大。", ["mhc", "hyper-conn"]),
  P("2603.15031", "Attention Residuals", "用 attention 決定要讀前面哪幾層的輸出。", ["attnres", "residual"]),
  P("1607.06450", "Layer Normalization", "在單一樣本內做正規化，不受 batch 大小影響。", ["layernorm", "normalization"]),
  P("1910.07467", "RMSNorm", "LayerNorm 去掉「減平均」，一樣好用但更快。", ["rmsnorm", "layernorm"]),
  P("2002.04745", "Pre-LN Transformer", "norm 放在子層之前，訓練就穩定很多。", ["prepost", "lr-schedule"]),
  P("2503.10622", "DyT", "用一個 tanh 取代 normalization。", ["dyt", "normalization"]),
  P("2002.05202", "GLU Variants（SwiGLU）", "FFN 多一條 gate，品質就變好。", ["glu", "activation-fn"]),
  P("2601.07372", "Engram", "固定的知識用查表，不用每次都算。", ["engram", "ngram"]),
  P("1807.03819", "Universal Transformer", "同一層重複使用，層數變成可以調整的次數。", ["looped"]),
  P("2502.05171", "Recurrent Depth", "想久一點，但不把過程寫成文字。", ["looped", "reasoning"]),
  P("2502.09992", "LLaDA", "語言模型不一定要從左寫到右。", ["diffusion-lm"]),
  P("2205.14135", "FlashAttention", "瓶頸不是計算，是搬資料。", ["flash-attention", "roofline"]),
  P("2307.08691", "FlashAttention-2", "重新分配 GPU 的工作，比第一版再快約 2 倍。", ["flash-attention"]),
  P("2403.02310", "Sarathi-Serve", "把長 prompt 切段，不讓別人的 decode 停下來等。", ["chunked-prefill", "continuous-batching"]),
  P("2311.18677", "Splitwise", "prefill 和 decode 放在不同的機器上。", ["pd-disagg", "prefill-decode"]),
  P("2401.09670", "DistServe", "prefill 和 decode 分到不同的 GPU。", ["pd-disagg", "ttft"]),
  P("2407.00079", "Mooncake", "以 KV cache 為中心來設計整個服務。", ["kv-pool", "cache-aware-routing", "pd-disagg"]),
  P("2303.06865", "FlexGen", "一張 16GB 的 GPU 也能跑 1750 億參數的模型。", ["kv-offload", "kv-quant"]),
  P("1904.09751", "Nucleus Sampling（top-p）", "只從累積機率前 p 的候選裡抽。", ["top-p", "sampling", "beam-search"]),
  P("2407.01082", "min-p", "模型越有把握，篩選就越嚴格。", ["min-p", "top-p"]),
  P("2312.07104", "SGLang（RadixAttention）", "多次呼叫之間，自動重用相同的前綴。", ["prefix-caching", "constrained-decoding"]),
  P("2411.15100", "XGrammar", "讓模型輸出合法的 JSON，幾乎不增加時間。", ["constrained-decoding"]),
  P("2211.17192", "Speculative Decoding", "小模型先猜，大模型一次檢查。", ["speculative"]),
  P("2302.01318", "Speculative Sampling", "小模型先猜，大模型一次檢查好幾個字。", ["speculative"]),
  P("2305.09781", "SpecInfer", "一次猜一棵樹，不只猜一條路。", ["speculative"]),
  P("2401.10774", "Medusa", "不用另外的小模型，直接多加幾個 head 來猜。", ["speculative", "mtp"]),
  P("2402.02057", "Lookahead Decoding", "沒有草稿模型，也能一次產生多個字。", ["speculative"]),
  P("2404.19737", "Multi-token Prediction", "訓練時就同時預測後面好幾個 token。", ["mtp"]),
  P("2401.15077", "EAGLE", "猜下一個 hidden，比直接猜 token 容易。", ["eagle1", "speculative"]),
  P("2406.16858", "EAGLE-2", "依內容決定要猜多深、多寬。", ["eagle2", "speculative"]),
  P("2503.01840", "EAGLE-3", "不再預測特徵，直接預測 token。", ["eagle3", "speculative"]),
  P("2602.06036", "DFlash", "草稿不用一個一個猜，用 diffusion 一次猜一整塊。", ["dflash", "dspark"]),
  P("2607.05147", "DSpark", "依信心和系統忙碌程度，決定要猜多長。", ["dspark", "mtp"]),
  P("2309.06180", "vLLM（PagedAttention）", "KV cache 學作業系統，用分頁來管理。", ["paged-attention", "prefix-caching"]),
  P("2306.14048", "H2O", "只留下常被注意的 token 和最近的 token。", ["h2o", "kv-eviction"]),
  P("2309.17453", "StreamingLLM", "留住最前面幾個 token，對話就能一直下去。", ["streaming-llm", "attention-sink"]),
  P("2404.14469", "SnapKV", "看 prompt 的最後一段，就知道該留哪些 KV。", ["snapkv", "kv-eviction"]),
  P("2406.10774", "Quest", "依目前的 query，只讀取需要的 KV 頁。", ["quest", "kv-eviction"]),
  P("2402.02750", "KIVI", "把 KV cache 壓到 2-bit。", ["kivi", "kv-quant"]),
  P("2504.19874", "TurboQuant", "先隨機旋轉再量化，誤差接近理論下限。", ["turboquant", "kv-quant"]),
  P("2208.07339", "LLM.int8()", "挑出少數特別大的數值，其他全部用 8-bit。", ["bnb-int8"]),
  P("2211.10438", "SmoothQuant", "把量化的困難從 activation 移到權重。", ["smoothquant", "quant"]),
  P("2210.17323", "GPTQ", "量化一個權重後，用其他權重補回誤差。", ["gptq"]),
  P("2306.00978", "AWQ", "先保護重要的權重，再量化。", ["awq"]),
  P("2404.00456", "QuaRot", "先旋轉座標，離群值就不見了。", ["hadamard", "turboquant"]),
  P("2405.16406", "SpinQuant", "旋轉矩陣不要隨機，用學的。", ["hadamard", "quant"]),
  P("2209.05433", "FP8 Formats for Deep Learning", "定義 E4M3 和 E5M2 兩種 8-bit 浮點格式。", ["fp8", "fp8-variants"]),
  P("2310.10537", "Microscaling（MX）", "一小組數字共用一個 scale，8 bit 以下也能用。", ["mx-formats", "mxfp4", "e8m0"]),
  P("2402.17764", "BitNet b1.58", "權重只用 −1、0、+1，從頭開始訓練。", ["ternary", "qat"]),
  P("1412.6980", "Adam", "每個參數都有自己的步伐大小。", ["adamw"]),
  P("1711.05101", "AdamW", "把 weight decay 從梯度裡拿出來。", ["adamw"]),
  P("2502.16982", "Muon is Scalable", "讓 Muon 也能訓練大模型。", ["muon", "adamw"]),
  P("1604.06174", "Gradient Checkpointing", "少存一點中間結果，需要時再算一次。", ["grad-checkpoint"]),
  P("1710.03740", "Mixed Precision Training", "用 16-bit 計算，保留 32-bit 的主權重。", ["mixed-precision", "fp16"]),
  P("1909.08053", "Megatron-LM", "把同一層切到多張 GPU 上計算。", ["tp"]),
  P("1910.02054", "ZeRO", "每張 GPU 只保存一部分訓練狀態。", ["dp"]),
  P("2106.09685", "LoRA", "只訓練兩個小矩陣，不動原本的權重。", ["lora"]),
  P("2305.14314", "QLoRA", "把模型壓成 4-bit 再加 LoRA，一張卡就能微調。", ["qlora", "nf4", "lora"]),
  P("2402.09353", "DoRA", "把權重拆成大小和方向，再分開微調。", ["dora", "lora"]),
  P("1503.02531", "Knowledge Distillation", "讓小模型學大模型的「想法」，不只學答案。", ["distillation", "temperature"]),
  P("1707.06347", "PPO", "每次更新不要離舊策略太遠，訓練就穩定。", ["rlhf"]),
  P("2203.02155", "InstructGPT", "用人的偏好來訓練，模型才會聽指令。", ["sft", "rlhf"]),
  P("2212.08073", "Constitutional AI", "用一份原則清單，讓 AI 監督 AI。", ["rlhf"]),
  P("2305.18290", "DPO", "不用評分模型，也不用 RL，直接從偏好資料學。", ["dpo", "rlhf"]),
  P("2402.01306", "KTO", "只要知道回答好或不好，不用成對比較。", ["dpo"]),
  P("2201.11903", "Chain-of-Thought", "請模型把步驟寫出來，答案就變準了。", ["reasoning"]),
  P("2203.11171", "Self-Consistency", "同一題多想幾次，選最多次出現的答案。", ["reasoning", "sampling"]),
  P("2203.14465", "STaR", "答對的思考過程，拿來訓練自己。", ["reasoning", "sft"]),
  P("2305.20050", "Let's Verify Step by Step", "每一步都給回饋，比只看最後答案好。", ["reasoning", "rlhf"]),
  P("2408.03314", "Scaling Test-Time Compute", "讓模型想久一點，有時比換更大的模型划算。", ["reasoning"]),
  P("2501.19393", "s1", "1000 個例子，加上一個「Wait」。", ["reasoning", "sft"]),
  P("2402.03300", "DeepSeekMath（GRPO）", "同一題答很多次，用平均分當基準。", ["grpo"]),
  P("2501.12948", "DeepSeek-R1", "只獎勵答對，模型自己學會長時間思考。", ["grpo", "reasoning", "distillation"]),
  P("2503.14476", "DAPO", "完整公開的大規模 RL 訓練系統。", ["grpo", "reasoning"]),
  P("2503.20783", "Understanding R1-Zero（Dr. GRPO）", "檢查 R1-Zero 的進步到底來自哪裡。", ["grpo", "reasoning"]),
  P("2507.18071", "GSPO", "以整段回答為單位計算比例，不逐個 token 算。", ["grpo", "moe"]),
  P("2005.11401", "RAG", "回答之前先查資料，再根據資料寫。"),
  P("2210.03629", "ReAct", "想一步、做一步，再看結果決定下一步。", ["reasoning"]),
  P("2302.04761", "Toolformer", "模型自己學會什麼時候該用工具。", ["sft"]),
  P("2405.15793", "SWE-agent", "替 agent 設計專用的操作介面。"),
  P("2602.02276", "Kimi K2.5（Agent Swarm）", "把複雜任務拆開，讓多個 agent 平行處理。", ["moe"]),
  P("2010.11929", "ViT", "把圖片切成小塊，當成 token 丟進 Transformer。", ["vit"]),
  P("2307.06304", "NaViT", "圖片不用縮放成固定大小，像文字一樣打包。", ["dynamic-res", "packing", "vit"]),
  P("2103.00020", "CLIP", "用網路上的圖文配對，讓圖和文字住在同一個空間。", ["clip-siglip"]),
  P("2303.15343", "SigLIP", "每組圖文各自判斷配不配，不用跟全部比較。", ["clip-siglip"]),
  P("2502.14786", "SigLIP 2", "加強語意、定位和多語言能力的影像 encoder。", ["clip-siglip", "dynamic-res"]),
  P("2204.14198", "Flamingo", "給幾個圖文例子，就能做新的影像任務。", ["cross-attention", "resampler"]),
  P("2301.12597", "BLIP-2", "視覺和語言模型都不動，只訓練中間的橋。", ["resampler", "projector"]),
  P("2304.08485", "LLaVA", "用一個小投影層，把影像 encoder 接上語言模型。", ["projector", "vit"]),
  P("2405.09818", "Chameleon", "圖片和文字都變成 token，從頭一起訓練。", ["early-fusion", "qknorm"]),
  P("2409.12191", "Qwen2-VL", "圖片多大，就用多少個 token。", ["mrope", "dynamic-res", "merger"]),
  P("2502.13923", "Qwen2.5-VL", "看得懂文件、長影片，也能操作電腦。", ["window-attn", "mrope", "dynamic-res"]),
  P("2511.21631", "Qwen3-VL", "把 ViT 多個層的特徵送進語言模型。", ["deepstack", "mrope"]),
  P("2212.04356", "Whisper", "用 68 萬小時的網路語音訓練辨識模型。", ["audio-encoder"]),
];
export const PAPER_BY_ID = new Map(PAPERS.map(p => [p.id, p]));

// glossary.js 沒有寫論文連結的方法，在這裡補
const EXTRA = { mfa: ["2412.19255"], dyt: ["2503.10622"], retnet: ["2307.08621"], tpa: ["2501.06425"], moh: ["2410.11842"], "duo-attn": ["2410.10819"],
  "hybrid-heads": ["2411.13676"], "diff-attn": ["2410.05258"], pyramidkv: ["2406.02069"] };
const arxivId = u => (/arxiv\.org\/(?:abs|pdf|html)\/(\d{4}\.\d{4,5})/.exec(u || "") || [])[1];
/** 一個方法引用的 arXiv 論文：[{id, title, date, ...}]，舊的在前 */
export const papersOf = t => [...new Set([t.source, ...(t.sources || []).map(s => s[1])].map(arxivId).concat(EXTRA[t.id] || []).filter(id => META[id]))]
  .map(id => ({ id, ...META[id] })).sort((a, b) => a.date.localeCompare(b.date));
/** 提到某個術語的重點論文 */
export const notesFor = id => PAPERS.filter(p => p.terms.includes(id));

const citedBy = new Map();
for (const t of TERMS) for (const p of papersOf(t)) citedBy.set(p.id, [...(citedBy.get(p.id) || []), t.id]);
const place = new Map(TOPICS.flatMap(t => t.branches.flatMap(b => b.ids.map(id => [id, { topic: t.id, branch: b.title }]))));
/** 全部論文，新的在前。key：重點論文（有一句話定位）；refs：和它有關的術語（自己列的 + 引用它的） */
export const LIBRARY = [...new Set([...PAPERS.map(p => p.id), ...citedBy.keys()])].filter(id => META[id]).map(id => {
  const p = PAPER_BY_ID.get(id);
  return { id, ...META[id], ...place.get(id), name: p?.name ?? NAMES[id] ?? META[id].title.split(":")[0], one: p?.one ?? "", key: !!p, refs: [...new Set([...(p?.terms || []), ...(citedBy.get(id) || [])])] };
}).sort((a, b) => b.date.localeCompare(a.date) || b.id.localeCompare(a.id));
export const LIB_BY_ID = new Map(LIBRARY.map(p => [p.id, p]));

export const paperUrl = id => `https://arxiv.org/abs/${id}`;
/** 一筆 BibTeX（作者只有第一位，其他寫 others） */
export function bibtex(p) {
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
export { TERM_BY_ID, TOPICS };
