/*
 * 還在研究階段的方法（多半只有單篇論文、還沒有普及）。它們仍然是 glossary.js 的 TERMS，圖解和連結照常運作，
 * 只是列在論文庫，不列在術語百科的目錄。方法普及之後，把 id 從這裡刪掉就會回到術語百科。
 * 每一頁都會用到這份清單，所以獨立成一個小檔案，不要在這裡 import 術語或論文資料。
 */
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

export const paperUrl = id => `https://arxiv.org/abs/${id}`;
