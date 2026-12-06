/*
 * 推論時跟著序列走的記憶體：KV cache 和 linear attention 的固定狀態。架構檔的 kv(s) 用 makeKv() 回傳明細，
 * 記憶體計算機逐項列出算式，術語說明、重點整理也用同一份資料，數字才會一致。
 *
 *   cache: [{name, layers, elems, what, window?}]
 *     每層、每個 token 要存 elems 個數（K 和 V 加起來），乘上 KV cache 精度的 bytes。
 *     window：sliding window 層最多只存最近 window 個 token（推論框架都只保留這麼多）。
 *   state: [{name, layers, bytes, what}]
 *     每層、每個序列固定 bytes，不隨長度增加（Gated DeltaNet 的遞迴狀態、卷積狀態）。
 */
export function makeKv(cache, state = [], extra = {}) {
  cache = cache.filter(g => g && g.layers > 0);
  state = state.filter(g => g && g.layers > 0);
  return {
    cache, state, ...extra,
    /** 所有 KV 層、每 token、BF16，不考慮 sliding window（「每 token 多少」的說法用） */
    perTok: cache.reduce((a, g) => a + g.layers * g.elems * 2, 0),
    /** 固定狀態合計（每個序列） */
    stateTotal: state.reduce((a, g) => a + g.layers * g.bytes, 0),
  };
}

/** 某個 context 長度要存幾個 token：sliding window 層最多 window 個 */
const GB = 1024 ** 3;
/**
 * 執行時大約需要的記憶體（摘要卡的數字和記憶體計算機共用同一份算式）
 * w：權重 bytes；set：{ctx, batch, kvBits}，ctx 為 null 時用 32K（模型支援的話）
 */
export function memEstimate(w, kv, maxPos, set) {
  const max = maxPos || 131072;
  const ctx = set.ctx && set.ctx <= max ? set.ctx : Math.min(32768, max);
  const kvB = kvAt(kv, ctx, set.kvBits / 8, set.batch);
  const st = (kv?.stateTotal || 0) * set.batch;
  const extra = Math.max(1 * GB, w * 0.1);   // 額外開銷粗估：框架本身、暫存的 activation。取 1 GB 或權重的 10%，取大的
  return { max, ctx, kvB, st, extra, total: w + kvB + st + extra };
}
export const tokensOf = (g, ctx) => g.window ? Math.min(ctx, g.window) : ctx;

/** context 長度 ctx、每個數 bytes（BF16 = 2、FP8 = 1）、batch 個序列時，KV cache 合計 */
export const kvAt = (kv, ctx, bytes = 2, batch = 1) =>
  kv ? kv.cache.reduce((a, g) => a + g.layers * g.elems * bytes * tokensOf(g, ctx), 0) * batch : 0;

/** 不管 sliding window、每層都存完整 context 時的 KV cache（拿來對照 sliding window 省了多少） */
export const kvNoWindow = (kv, ctx, bytes = 2, batch = 1) =>
  kv ? kv.cache.reduce((a, g) => a + g.layers * g.elems * bytes * ctx, 0) * batch : 0;
