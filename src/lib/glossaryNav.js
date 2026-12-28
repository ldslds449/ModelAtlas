/*
 * 術語百科的導覽：大分區 → 類別 → 小分組，以及搜尋排序。
 * 新增類別時：glossary.js 的 CATEGORIES、這裡的 SECTIONS 和 CAT_COLOR 都要加。
 */
import { TERMS, CATEGORIES } from "./glossary.js";
import { COMPARISONS } from "./comparisons.js";

export const SECTIONS = [
  { id: "arch", title: "模型結構", desc: "一個 token 進到模型之後經過哪些運算", cats: ["Attention 與序列混合", "位置編碼", "FFN 與 MoE", "Residual 與 Norm", "Embedding 與輸出", "多模態", "模型架構與生成方式"] },
  { id: "infer", title: "推論與部署", desc: "怎麼把模型跑得又快又省", cats: ["推論與服務", "KV cache", "Speculative decoding", "量化", "精度與檔案格式"] },
  { id: "train", title: "訓練與微調", desc: "模型怎麼學會現在的能力", cats: ["訓練", "微調", "平行化"] },
];
// 每個類別一個顏色（和計算圖方塊的顏色一致）
export const CAT_COLOR = { "Attention 與序列混合": "attn", "位置編碼": "rope", "FFN 與 MoE": "mlp", "Residual 與 Norm": "norm",
  "Embedding 與輸出": "emb", "多模態": "sh", "模型架構與生成方式": "muted", "推論與服務": "ok", "KV cache": "attn", "Speculative decoding": "fg",
  "平行化": "edge", "訓練": "accent", "微調": "err", "量化": "warn", "精度與檔案格式": "mlp-2" };
// 術語很多的類別再分小組（沒列到的放在「其他」）
const SUB = {
  "推論與服務": [
    ["階段與效能指標", ["prefill-decode", "ttft", "roofline"]],
    ["排程與加速", ["continuous-batching", "chunked-prefill", "pd-disagg", "flash-attention"]],
    ["取樣：基本方法", ["sampling", "greedy", "beam-search", "temperature"]],
    ["取樣：截斷候選", ["top-k", "top-p", "min-p", "typical-p", "top-n-sigma", "xtc"]],
    ["取樣：避免重複與控制變化", ["rep-penalty", "dry", "mirostat"]],
    ["輸入與輸出格式", ["chat-template", "constrained-decoding"]],
  ],
  "Speculative decoding": [
    ["基本概念與內建草稿器", ["speculative", "mtp"]],
    ["讀 hidden 的草稿器：EAGLE", ["eagle1", "eagle2", "eagle3", "eagle31", "eagle4", "p-eagle"]],
    ["一次猜一整塊", ["dflash", "dflash2", "dspark", "lilicorr"]],
  ],
  "Attention 與序列混合": [
    ["基本概念", ["attention", "global-attention", "kvcache", "cross-attention", "qknorm", "softcap", "gated-attn", "attention-sink", "selective-attn", "mta"]],
    ["Head 與 KV 怎麼分配", ["mha", "gqa", "mqa", "mla", "gta", "gla-latent", "mfa", "tpa", "vha", "shared-kv", "moh", "duo-attn", "hybrid-heads", "diff-attn"]],
    ["可見範圍與稀疏", ["sliding", "chunked-attn", "static-sparse", "reformer", "linformer", "nsa", "dsa", "kpool-indexer", "msa", "moba", "qsa", "dash", "compressed-attn"]],
    ["Linear attention 與 SSM", ["linear-attn", "performer", "retnet", "lightning", "gated-linear-attn", "deltanet", "gdn", "gdp", "kda", "ark", "mamba", "mamba2", "rwkv", "log-linear", "short-conv", "hyena"]],
    ["長期記憶", ["infini-attn", "test-time-memory"]],
  ],
  "FFN 與 MoE": [
    ["FFN", ["ffn", "activation-fn", "glu", "relu2", "situ", "parallel-block", "ffn-memory", "memory-layer", "kan"]],
    ["MoE 結構", ["moe", "fine-grained-moe", "shared-expert", "moe-layout", "latent-moe", "identity-expert", "hetero-moe", "global-experts", "peer", "moe-attention", "mod", "soft-moe"]],
    ["Router 與負載平衡", ["moe-router", "group-routing", "multi-router", "expert-choice", "hash-routing", "dynamic-k", "routing-free", "aux-loss", "aux-free-balance", "router-z-loss", "moe-capacity"]],
    ["MoE 的執行與部署", ["scmoe", "head-parallel", "eplb", "expert-offload", "expert-pruning", "moe-quant"]],
    ["MoE 的訓練與組合", ["upcycling", "routing-replay", "modular-moe", "lora-moe"]],
  ],
  "Residual 與 Norm": [
    ["Residual 基礎", ["residual", "highway", "residual-scaling", "stochastic-depth", "laurel"]],
    ["多條 stream 與跨層讀取", ["hyper-conn", "mhc", "gr", "attnres", "denseformer", "value-residual"]],
    ["Normalization", ["normalization", "prepost", "layernorm", "rmsnorm", "dyt"]],
  ],
  "精度與檔案格式": [
    ["浮點數", ["fp64", "fp32", "tf32", "bf16", "fp16", "fp8", "fp8-variants", "fp6", "fp4", "nf4", "posit"]],
    ["整數與極低位元", ["int-dtype", "small-int", "ternary"]],
    ["一組共用 scale 的格式", ["mx-formats", "mxfp4", "nvfp4", "e8m0", "bfp"]],
    ["GGUF / ggml 型別", ["ggml-types", "gguf-legacy", "kquant", "iquant", "ggml-lowbit"]],
    ["檔案格式", ["safetensors", "gguf-format", "pytorch-pickle", "onnx", "trt-engine"]],
  ],
  "KV cache": [
    ["記憶體配置", ["paged-attention", "vattention", "kv-preemption"]],
    ["前綴重用與保留", ["prefix-caching", "pic-cache", "prefix-cache-eviction", "kv-ttl", "kv-isolation"]],
    ["淘汰 token", ["kv-eviction", "streaming-llm", "h2o", "snapkv", "pyramidkv", "future-kv", "rkv", "dms"]],
    ["全部保留，只讀相關的", ["quest", "kv-retrieval"]],
    ["合併或濃縮 token", ["kv-merging", "cartridge"]],
    ["量化", ["kv-quant", "kivi", "turboquant", "kv-mixed-quant", "fp4-kv"]],
    ["低秩、跨層與無損壓縮", ["kv-lowrank", "kv-layer-merge", "lossless-kv"]],
    ["搬到 CPU / SSD 與載回", ["kv-offload", "kv-tier-policy", "layerwise-kv", "kv-restore"]],
    ["跨機器、跨模型共用", ["kv-pool", "cachegen", "cache-aware-routing", "kv-comm"]],
  ],
};

for (const c of CATEGORIES) if (!CAT_COLOR[c] || !SECTIONS.some(s => s.cats.includes(c))) console.warn(`glossaryNav：類別「${c}」沒有放進 SECTIONS / CAT_COLOR`);

/** 類別裡的術語，分成小組：[[小組名稱或 null, 術語[]], ...] */
export function groupsOf(cat, list = TERMS) {
  const terms = list.filter(t => t.cat === cat);
  const sub = SUB[cat];
  if (!sub) return [[null, terms]];
  const used = new Set(sub.flatMap(([, ids]) => ids));
  const out = sub.map(([name, ids]) => [name, ids.map(id => terms.find(t => t.id === id)).filter(Boolean)]);
  const rest = terms.filter(t => !used.has(t.id));
  if (rest.length) out.push(["其他", rest]);
  return out.filter(([, l]) => l.length);
}
export const sectionOf = cat => SECTIONS.find(s => s.cats.includes(cat));
/** 給標籤用的短名稱：縮寫夠短就用縮寫 */
export const shortName = t => t.abbr && t.abbr.length <= 8 && /^[A-Za-z0-9-]+$/.test(t.abbr) ? t.abbr : t.name;

const norm = s => String(s ?? "").toLowerCase().normalize("NFKC");
/** 單一關鍵字對一個術語的分數：名稱 / 縮寫 / 別名完全相同 > 開頭相同 > 包含 > 摘要 > 內文 */
function scoreTerm(t, k) {
  const keys = [t.name, t.abbr, t.id, ...t.aliases].map(norm);
  if (keys.some(x => x === k)) return 100;
  if (keys.some(x => x.startsWith(k))) return 80;
  if (keys.some(x => x.includes(k))) return 60;
  if (norm(t.summary).includes(k)) return 35;
  if (norm(t.cat).includes(k)) return 25;
  if ([t.plain, t.what, ...(t.uses || [])].some(x => norm(x).includes(k))) return 15;
  return 0;
}
/** 搜尋術語和比較表；多個關鍵字（空白分開）要全部符合。回傳 [{kind:"term"|"cmp", item, score}]，分數高的在前 */
export function searchGlossary(q, list = TERMS) {
  const ks = norm(q).trim().split(/\s+/).filter(Boolean);
  if (!ks.length) return [];
  const out = [];
  for (const t of list) {
    const sc = Math.min(...ks.map(k => scoreTerm(t, k)));
    if (sc) out.push({ kind: "term", item: t, score: sc });
  }
  for (const c of COMPARISONS) {
    const hay = [c.title, ...c.rows.map(r => r.term || r.name)].map(norm);
    const sc = Math.min(...ks.map(k => hay[0].includes(k) ? 70 : hay.some(h => h.includes(k)) ? 30 : norm(c.intro).includes(k) ? 20 : 0));
    if (sc) out.push({ kind: "cmp", item: c, score: sc });
  }
  return out.sort((a, b) => b.score - a.score || (a.kind === "cmp") - (b.kind === "cmp"));
}
