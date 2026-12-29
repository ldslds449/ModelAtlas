<!-- 依名稱選擇圖解（glossary.js 的 diagram 欄位；一個術語可以有多張，diagram 寫成陣列） -->
<script module>
  // 每張圖分開打包，用到才下載；下載過的留著，之後直接畫
  const FILES = import.meta.glob(["./*.svelte", "!./Diagram.svelte", "!./Figure.svelte", "!./Tex.svelte"], { import: "default" });
  let loaded = $state.raw({}), failed = $state.raw({});
  const jobs = {};
  const load = f => jobs[f] ??= FILES[`./${f}.svelte`]().then(c => { loaded = { ...loaded, [f]: c }; failed = { ...failed, [f]: false }; }, () => { delete jobs[f]; failed = { ...failed, [f]: true }; });
</script>

<script>
  const MAP = { "mtp-chain": "Mtp", "cmp-mtp-types": "Mtp", "fp64-bits": "Dtypes", "tf32-bits": "Dtypes", "fp8-ranges": "Dtypes", "fp6-values": "Dtypes", "e8m0-steps": "Dtypes", "mx-family": "Dtypes", "bfp-share": "Dtypes", "posit-regime": "Dtypes", "int-widths": "Dtypes", "ternary-pack": "Dtypes", "ggml-lowbit": "Dtypes", "ggml-block": "Dtypes", "cmp-ggml-types": "Dtypes", "cmp-block-formats": "Dtypes", "cmp-gguf-presets": "Dtypes",
    "ffn-flow": "FfnTech", "ffn-params": "FfnTech", "act-curves": "FfnTech", "act-why": "FfnTech", "relu2": "FfnTech", "parallel-block": "FfnTech", "ffn-memory": "FfnTech", "memory-layer": "FfnTech", "kan": "FfnTech", "cmp-ffn-types": "FfnTech",
    "hyper-conn": "ResidualTech", "attnres": "ResidualTech", "attnres-block": "ResidualTech", "denseformer": "ResidualTech", "value-residual": "ResidualTech", "residual-scaling": "ResidualTech", "stochastic-depth": "ResidualTech", "highway": "ResidualTech", "laurel": "ResidualTech", "cmp-residual-types": "ResidualTech",
    "selective-attn": "AttnMore", "mta": "AttnMore", "linformer": "AttnMore", "performer": "AttnMore", "reformer": "AttnMore", "hyena": "AttnMore", "log-linear": "AttnMore", "infini-attn": "AttnMore", "ttt-state": "AttnMore", "titans": "AttnMore",
    "kv-merging": "KvTech", "kv-layer-merge": "KvTech", "kivi": "KvTech", "turboquant": "KvTech", "kv-mixed-quant": "KvTech", "fp4-kv": "KvTech", "kv-lowrank": "KvTech", "future-kv": "KvTech", "rkv": "KvTech", "dms": "KvTech", "kv-retrieval": "KvTech", "pic-cache": "KvTech", "cachegen": "KvTech", "lossless-kv": "KvTech", "kv-pool": "KvTech", "layerwise-kv": "KvTech", "kv-restore": "KvTech", "kv-ttl": "KvTech", "cartridge": "KvTech", "vattention": "KvTech", "kv-isolation": "KvTech", "kv-comm": "KvTech", "cmp-kv-compress": "KvTech",
    "expert-choice": "MoeTech", "hash-routing": "MoeTech", "moe-capacity": "MoeTech", "router-z-loss": "MoeTech", "soft-moe": "MoeTech", "dynamic-k": "MoeTech", "routing-free": "MoeTech", "hetero-moe": "MoeTech", "global-experts": "MoeTech", "peer": "MoeTech", "moe-attention": "MoeTech", "mod": "MoeTech", "scmoe": "MoeTech", "head-parallel": "MoeTech", "upcycling": "MoeTech", "eplb": "MoeTech", "expert-offload": "MoeTech", "expert-pruning": "MoeTech", "moe-quant": "MoeTech", "routing-replay": "MoeTech", "modular-moe": "MoeTech", "lora-moe": "MoeTech", "cmp-moe-serving": "MoeTech",
    "dash-select": "FrontierFigs", "vha-mix": "FrontierFigs", "situ-curve": "FrontierFigs", "rq-steps": "FrontierFigs",
    attention: "Attention", gqa: "Gqa", kvcache: "KvCache", mask: "Mask", delta: "Delta", qsa: "Qsa", rope: "Rope", mrope: "Mrope",
    glu: "Glu", moe: "Moe", prepost: "PrePost", gr: "Gr", ngram: "Ngram", patch: "Patch", mla: "Mla",
    "softcap": "Softcap", "gated-attn": "GatedAttn", "qknorm": "QkNorm", "partial-rope": "PartialRope", "abspos": "AbsPos", "rmsnorm": "RmsNorm", "embedding": "Embedding", "lmhead": "LmHead", "tied": "Tied", "mlm": "Mlm", "projector": "Projector", "window-attn": "WindowAttn", "deepstack": "DeepStack", "quant": "Quant", "muon": "Muon",
    "speculative": "Speculative", "mtp-gemma4": "Speculative", "mtp-qwen3-next": "Speculative", "dflash": "Speculative", "dflash2": "Speculative", "dspark": "Speculative", "lilicorr": "Speculative", "eagle1": "Speculative", "eagle2": "Speculative", "eagle3": "Speculative", "eagle31": "Speculative", "eagle4": "Speculative", "p-eagle": "Speculative",
    "jsh-vs-gen": "JointHead", "jsh-flow": "JointHead", "cro-flow": "CodeReadout", "cro-mask": "CodeReadout", "kpool-pool": "KPool", "kpool-select": "KPool", "cmp-pool": "CompressAttn", "cmp-read": "CompressAttn", "cmp-cost": "CompressAttn", "hadamard-spread": "Hadamard", "hadamard-flow": "Hadamard", "hadamard-where": "Hadamard", "norm-softmax": "NormWhy", "norm-stream": "NormWhy", "ark-route": "Ark", "ark-read": "Ark", "ark-layout": "Ark",
    "gdn-memory": "GdnMemory", "gdn-rw": "GdnRw", "gdn-delta": "GdnDelta", "gdn-gate": "GdnGate", "gdp-steps": "GdpSteps",
    "attn-matrix": "AttnMatrix", "gqa-cache": "GqaCache", "kv-growth": "KvGrowth", "receptive": "Receptive", "moe-balance": "MoeBalance", "residual-stream": "ResidualStream", "attention-sink": "SinkProb", "short-conv": "ConvWindow", "nope": "NopeLayers", "mxfp4": "Mxfp4Block", "shared-kv": "SharedKvLayers", "compressed-attn": "CsaHca", "per-layer-embedding": "PleTable", "mhc": "MhcStreams", "mamba2": "MambaState",
    "kquant-block": "KQuantBlock", "kquant-mix": "KQuantMix",
    "cross-attn": "AttnExtra", "alibi": "AttnExtra", "dsa-index": "AttnExtra", "msa-block": "AttnExtra", "engram": "AttnExtra",
    "attn-compare": "SeqPatterns", "pat-chunked": "SeqPatterns", "pat-static": "SeqPatterns", "pat-moba": "SeqPatterns", "pat-nsa": "SeqPatterns", "pat-retnet": "SeqPatterns", "linear-order": "SeqPatterns", "mamba-select": "SeqPatterns", "rwkv-block": "SeqPatterns",
    "gen-ar": "GenSteps", "gen-diffusion": "GenSteps", "looped": "GenSteps", "reasoning": "GenSteps",
    "prefill-decode": "Serving", "ttft": "Serving", "roofline": "Serving", "continuous-batching": "Serving", "chunked-prefill": "Serving", "paged-attention": "Serving", "prefix-caching": "Serving", "pd-disagg": "Serving", "flash-attention": "Serving", "sampling": "Serving", "kv-offload": "Serving",
    "par-dp": "Parallel", "par-tp": "Parallel", "par-pp": "Parallel", "par-ep": "Parallel", "par-cp": "Parallel",
    "ce-loss": "Train", "fp-bits": "Train", "adamw": "Train", "lr-schedule": "Train", "grad-ckpt": "Train", "grad-accum": "Train", "packing": "Train", "sft-mask": "Train", "rlhf": "Train", "dpo": "Train", "grpo": "Train", "distill": "Train", "scaling": "Train", "qk-clip": "Train", "aux-free": "Train",
    "lora": "Finetune", "dora": "Finetune", "alora": "Finetune",
    "gptq": "QuantMore", "awq": "QuantMore", "smoothquant": "QuantMore", "int8-outlier": "QuantMore", "nf4": "QuantMore", "gguf-legacy": "QuantMore", "iquant": "QuantMore", "imatrix": "QuantMore", "nvfp4": "QuantMore", "qat": "QuantMore",
    "tokenizer": "Vlm", "chat-template": "Vlm", "rope-scaling": "Vlm", "clip": "Vlm", "dynamic-res": "Vlm", "resampler": "Vlm", "pixel-shuffle": "Vlm", "early-fusion": "Vlm", "audio": "Vlm",
    "head-share": "HeadVariants", "head-gta": "HeadVariants", "head-gla": "HeadVariants", "head-mfa": "HeadVariants", "head-tpa": "HeadVariants", "head-moh": "HeadVariants", "head-duo": "HeadVariants", "head-hybrid": "HeadVariants", "head-diff": "HeadVariants",
    "cmp-dtypes": "Formats", "dtype-range": "Formats", "bf16-trunc": "Formats", "int-vs-fp": "Formats", "cmp-model-formats": "Formats", "fmt-safetensors": "Formats", "fmt-pickle": "Formats", "fmt-gguf": "Formats", "fmt-onnx": "Formats", "fmt-trt": "Formats", "ln-vs-rms": "Norms", "dyt": "Norms", "cmp-norm-types": "Norms", "cmp-norm-placement": "Norms", "cmp-sampling": "Sampling", "samp-beam": "Sampling", "samp-greedy": "Sampling", "samp-temperature": "Sampling", "samp-top-k": "Sampling", "samp-top-p": "Sampling", "samp-min-p": "Sampling", "samp-rep-penalty": "Sampling", "samp-typical-p": "Sampling", "samp-top-n-sigma": "Sampling", "samp-xtc": "Sampling", "samp-dry": "Sampling", "samp-mirostat": "Sampling", "samp-constrained": "Sampling", "cmp-moe-routing": "MoeVariants", "cmp-moe-structure": "MoeVariants", "cmp-moe-balance": "MoeVariants", "moe-router": "MoeVariants", "moe-group": "MoeVariants", "moe-shared": "MoeVariants", "moe-fine": "MoeVariants", "moe-layout": "MoeVariants", "moe-latent": "MoeVariants", "moe-aux-loss": "MoeVariants", "cmp-attn-range": "CompareFigs", "cmp-head-alloc": "CompareFigs", "cmp-head-level": "CompareFigs", "cmp-linear-family": "CompareFigs", "cmp-gen-methods": "CompareFigs", "cmp-serving-tech": "CompareFigs", "cmp-parallelism": "CompareFigs", "cmp-train-stages": "CompareFigs", "cmp-finetune": "CompareFigs", "cmp-quant-methods": "CompareFigs", "cmp-vlm-connect": "CompareFigs", "kv-evict": "KvPolicy", "streaming-llm": "KvPolicy", "h2o": "KvPolicy", "snapkv": "KvPolicy", "pyramidkv": "KvPolicy", "quest": "KvPolicy", "prefix-evict": "KvPolicy", "kv-preempt": "KvPolicy", "kv-tier-policy": "KvPolicy", "cache-routing": "KvPolicy", "cmp-kv-evict": "KvPolicy", "cmp-kv-storage": "KvPolicy", };
  let { name } = $props();
  const file = $derived(MAP[name]), C = $derived(loaded[file]);
  $effect(() => { if (file) load(file); });
</script>

{#if C}<C {name} />
{:else if failed[file]}<p class="wait" role="status">圖解讀取失敗，重新整理後會再讀一次。</p>
{:else if file}<p class="wait" data-page-loading>圖解載入中…</p>{/if}

<style>
  .wait{margin:0;min-height:180px;display:grid;place-items:center;border:1px solid var(--line);border-radius:var(--r);background:var(--bg);color:var(--muted);font-size:var(--fs-label)}
</style>
