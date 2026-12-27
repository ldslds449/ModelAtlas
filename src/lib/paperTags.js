/*
 * 論文庫的標籤：補上分類看不到的跨主題關係（一篇論文只在一個分支，但可以有很多標籤）。
 *   [id, 名稱, 其他說法（搜尋也找得到，不會顯示）, 規則]
 * 規則用空白隔開，符合任何一條就有這個標籤：
 *   kv            整個主題
 *   kv/無損壓縮   一個分支（名稱裡的空白寫成 _）
 *   #rwkv         和這個術語有關的論文
 *   2405.04434    單獨一篇；前面加 - 是排除這一篇
 * 只在標籤能跨主題找到東西時才加；npm run check 會檢查規則指到的東西都存在。
 */
export const TAG_GROUPS = [
  ["類型", [
    ["report", "模型報告", "technical report 技術報告", "base/開放權重：dense base/開放權重：MoE_與混合 base/封閉模型的技術報告 mm/Qwen-VL_系列 2005.14165 2112.11446 2204.02311 2401.04088 2401.06066 2402.03300 2403.19887 2405.04434 2409.02060 2501.08313 2501.12599 2501.12948 2503.20215 2504.12285 2509.01322 2512.02556 2602.02276 2609.10715"],
    ["benchmark", "評測", "benchmark evaluation 測試 排行榜", "data/知識與程式評測 data/長_context_評測 data/人工與模型評分 agent/Agent_評測 2311.16502 2606.10525 2606.24775"],
    ["survey", "總覽", "survey review 綜述 回顧", "2307.15217 2401.05778 2404.14294 2407.06204 2602.06052 2604.00626 2604.08224"],
    ["analysis", "分析與實測", "analysis theory empirical study 理論 比較", "rl/RL_到底學到什麼 safety/從行為推回機制 safety/言行不一 2001.08361 2002.04745 2012.14913 2112.10684 2202.01169 2203.15556 2206.02915 2206.07682 2210.10760 2212.09720 2302.13214 2304.15004 2305.13297 2305.16264 2307.03172 2309.14322 2402.01781 2402.07871 2402.17762 2405.09673 2406.07887 2411.02355 2501.12352 2605.21803 2608.28809 2610.24343 2610.37914 2611.07654"],
    ["system", "系統", "system serving framework 框架 排程 部署", "infer/排程與_batch infer/Prefill_/_decode_分離 infer/資源有限的執行 kv/記憶體配置 kv/跨機器共用 kv/逐層搬移與還原 train/平行化 moe/放不進_GPU_時 attn/長序列的平行計算 2207.00032 2211.15841 2305.09781 2312.07104 2411.15100 2603.04428 2604.24971 2605.15565"],
    ["open-data", "公開資料", "dataset corpus 語料 資料集", "2101.00027 2204.05862 2305.20050 2306.01116 2402.00159 2406.11794 2406.17557 2409.17146"],
    ["fully-open", "訓練過程公開", "fully open reproducible 完全開放", "2205.01068 2211.05100 2304.01373 2402.00838 2409.02060 2409.17146 2501.00656"],
  ]],
  ["目標", [
    ["long-context", "長 context", "long context 長文 長序列", "attn/位置編碼與延長 attn/固定樣式的稀疏 attn/依內容挑選的稀疏 attn/長期記憶 attn/長序列的平行計算 data/長_context_評測 kv/淘汰不重要的_token kv/全部保留，只讀相關的 2403.05530 2404.11912 2501.08313 2606.19348"],
    ["fast-infer", "加速推論", "fast inference latency throughput 延遲 吞吐量", "spec infer/排程與_batch infer/Prefill_/_decode_分離 2205.14135 2207.00032 2211.05102 2307.08691 2404.14294 2601.20332"],
    ["low-memory", "省 KV cache", "kv cache compression 壓縮 記憶體", "attn/減少_KV_head kv/量化到幾個_bit kv/混合精度與預算分配 kv/淘汰不重要的_token kv/合併與濃縮 kv/低秩與跨層壓縮 kv/無損壓縮 kv/預測未來會用到誰 2412.10319 2604.24971"],
    ["cheap-train", "省訓練資源", "efficient training 便宜 少量 GPU", "train/節省記憶體 train/參數高效微調 2003.10555 2203.03466 2212.05055 2310.06694 2403.06504 2408.11796 2604.19835 2610.24343"],
    ["stable-train", "穩定訓練", "training stability 發散 不穩定", "arch/Residual_的起點 arch/Residual_的縮放 arch/Normalization 2202.08906 2309.14322 2501.00656 2502.16982 2507.18071 2510.11370 2512.01374 2512.24880 2605.18797"],
    ["local", "自己的電腦", "on-device edge local consumer 手機 個人電腦 裝置端", "infer/資源有限的執行 moe/放不進_GPU_時 2305.14314 2403.06504 2404.14219 2603.04428"],
  ]],
  ["技術", [
    ["moe", "MoE", "mixture of experts expert 專家", "moe base/開放權重：MoE_與混合 2403.05530 2403.19887 2405.04434 2407.10671 2412.19437 2501.08313 2505.09388 2512.02556 2612.40315"],
    ["linear", "線性與遞迴", "linear attention ssm rnn mamba recurrent 混合架構 hybrid", "attn/Linear_attention attn/SSM_與新型_RNN 2407.04620 2411.13676 2501.00663 2604.12374 2605.01106 2606.15007 2610.39418"],
    ["sparse", "稀疏 attention", "sparse attention", "attn/固定樣式的稀疏 attn/依內容挑選的稀疏 -1901.02860 2606.19348"],
    ["quant", "量化", "quantization low precision 低精度 bit", "quant -2402.17762 kv/量化到幾個_bit kv/混合精度與預算分配 2305.14314 2309.14717 2310.08659 2310.16795 2603.04428 2604.24971 2605.23078 2612.40315"],
    ["prune", "剪枝", "pruning sparsity 刪減", "train/剪枝 2402.14800 2408.11796 2510.13999 2611.07654"],
    ["distill", "蒸餾", "distillation teacher student 老師 學生", "train/蒸餾 2206.01861 2305.17888 2408.00118 2501.12948"],
    ["finetune", "微調", "fine-tuning sft peft instruction 指令", "train/參數高效微調 rl/指令微調 2210.11416 2212.10560 2305.14705 2312.09979 2403.03507 2404.13628"],
    ["rl", "強化學習", "reinforcement learning rlhf reward 獎勵", "rl/人類回饋與_PPO rl/GRPO_與後續修正 2503.09516 2504.13837 2504.20571 2506.10947 2510.11370 2512.01374 2605.15565 2611.06483"],
    ["synthetic", "合成資料", "synthetic data 生成資料", "2212.10560 2305.07759 2305.17888 2306.11644 2404.14219 2406.12034 2406.14532 2412.08905 2505.03335"],
    ["diffusion", "Diffusion", "diffusion 擴散 去噪", "arch/Diffusion_語言模型 2212.09748 2408.11039 2602.05859 2602.06036 2612.40315"],
    ["memory", "記憶", "memory 長期記憶", "attn/長期記憶 arch/把知識存成記憶 agent/反思與記憶 2602.15654"],
    ["retrieval", "檢索", "retrieval rag search 搜尋", "agent/檢索 2203.08913 2311.08252 2409.10516 2503.09516 2504.12516 2505.02922"],
  ]],
  ["應用", [
    ["reasoning", "推理", "reasoning thinking cot 思考", "#reasoning rl/用_prompt_引導推理 rl/用推理過程訓練 2311.12022 2501.12948 2502.14768 2503.18892 2504.20571 2505.03335 2505.24864 2506.10947 2506.21734 2507.06261 2510.04871 2602.22871"],
    ["math", "數學", "math", "2103.03874 2110.14168 2305.20050 2312.08935 2402.03300 2406.14532 2503.18892 2504.20571"],
    ["code", "程式", "code coding programming software 軟體 寫程式", "2107.03374 2306.11644 2307.07924 2308.00352 2310.06770 2402.01030 2403.07974 2405.15793 2407.01489 2407.16741"],
    ["agent", "Agent", "agent tool use 代理 工具", "agent -2002.08909 -2004.04906 -2004.12832 -2005.11401 -2112.04426 -2212.10496 -2310.11511 -2401.18059 -2404.05961 -2404.16130 safety/Agent_的安全 kv/Agent_的保留時間 kv/多個_agent_共用 2507.06261 2507.20534 2508.06471 2602.14516 2602.15763 2604.12374 2605.16637 2606.15007 2611.06483 2612.35428 2612.39625"],
    ["vision", "影像與影片", "vision image video multimodal vlm 圖片 多模態", "mm -2006.11477 -2212.04356 -2410.00037 2303.08774 2312.11805 2403.05530 2503.19786 2602.02276"],
    ["image-gen", "產生圖片", "image generation 生圖", "mm/從頭一起訓練"],
    ["audio", "語音", "speech audio 聲音", "mm/語音 2312.11805"],
    ["multilingual", "多語言", "multilingual translation 翻譯", "2006.16668 2105.13626 2110.03742 2211.05100 2212.04356 2403.04652 2404.16821 2502.14786 2611.07654"],
    ["safety", "安全", "safety security privacy attack 攻擊 隱私 越獄", "safety/言行不一 safety/監督更強的模型 safety/攻擊與隱私 safety/Agent_的安全 safety/浮水印與總覽 kv/隔離與安全 2204.05862 2212.08073 2307.15217 2406.11717 2512.23995"],
    ["small", "小模型", "small language model slm 輕量", "2305.07759 2306.11644 2310.06694 2401.02385 2403.08295 2404.14219 2407.07726 2408.11796 2506.21734 2510.04871"],
  ]],
].map(([title, tags]) => ({ title, tags: tags.map(([id, name, also, rules]) => ({ id, name, also, rules: rules.split(" ") })) }));
export const TAGS = TAG_GROUPS.flatMap(g => g.tags);
export const TAG_BY_ID = new Map(TAGS.map(t => [t.id, t]));

/** 規則指到哪篇論文：p = {id, topic, branch, refs} */
const hit = (r, p) => r[0] === "#" ? p.refs.includes(r.slice(1)) : /^\d/.test(r) ? r === p.id : r === p.topic || r === `${p.topic}/${(p.branch || "").replaceAll(" ", "_")}`;
export const tagsOf = p => TAGS.filter(t => !t.rules.includes("-" + p.id) && t.rules.some(r => r[0] !== "-" && hit(r, p))).map(t => t.id);
/** 沒有指到任何論文的規則（分支改名、打錯 id），給 npm run check 用 */
export const deadRules = lib => TAGS.flatMap(t => t.rules.filter(r => !lib.some(p => hit(r.replace(/^-/, ""), p))).map(r => `${t.name}：${r}`));
