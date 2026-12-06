/*
 * 計算圖的中間表示（IR）。所有架構都只用這四種節點，渲染器（GraphNode.svelte）只認得這四種。
 *
 *   op(label, {kind, shape, sub, w, from, to})       一個運算方塊
 *   grp(label, {kind, shape, sub, repeat, rvar, badge}, children)   可以展開 / 收合的群組
 *   res(...children)                                 用 residual 包起來的序列（輸出 = 輸入 + children）
 *   par([{label, c:[...]}, ...])                     並排的分支（分開計算，下一步合併）
 *
 * 共用欄位：
 *   kind   顏色分類：io emb attn mlp norm rope sh mm sm ew layer
 *   shape  這一步的輸出 shape，例如 ["B","T",4096]
 *   sub    方塊裡第二行的說明
 *   w      這一步用到的權重：[[tensor 名稱, shape], ...]；名稱可以帶 {i} {j} {e} 等變數，由外層 repeat 的 rvar 代入
 *   from   這一步另外接收的輸入（不在主流程上），例如 ["encoder 輸出"]；畫成「⇠ 來源」小標
 *   to     這一步的輸出另外送去的地方，例如 ["語言模型第 0–2 層"]；畫成「⇢ 去向」小標
 * grp：
 *   repeat 重複次數（例如層數），rvar 是 tensor 名稱裡對應的變數；badge 取代「× repeat」的文字
 *   root   最外層用，不畫外框
 */
import { prod } from "../format.js";

const flat = c => c.flat(9).filter(Boolean);
export const op  = (label, o = {}) => ({ t: "op", label, ...o });
export const grp = (label, o, c) => ({ t: "grp", label, ...o, c: flat(c) });
export const res = (...c) => ({ t: "res", c: flat(c) });
export const par = (b) => ({ t: "par", b: b.filter(Boolean).map(x => ({ label: x.label, c: flat(x.c) })) });
export const root = (...c) => grp("root", { root: true }, c);

/** 走訪所有節點：fn(node, parent) */
export function walk(n, fn, parent = null) {
  fn(n, parent);
  for (const c of (n.c || [])) walk(c, fn, n);
  for (const b of (n.b || [])) for (const c of b.c) walk(c, fn, n);
}

/** 參數量（repeat 會乘上去） */
export function paramsOf(n) {
  let p = 0;
  if (n.w) for (const [, sh] of n.w) p += prod(sh);
  for (const c of (n.c || [])) p += paramsOf(c);
  for (const b of (n.b || [])) for (const c of b.c) p += paramsOf(c);
  return p * (n.repeat || 1);
}

/** 展開 repeat，列出所有 tensor 名稱與 shape（dtype 由呼叫端補） */
export function expectedTensors(n, env = {}, out = []) {
  const visit = (node, e) => {
    if (node.repeat) { for (let i = 0; i < node.repeat; i++) inner(node, { ...e, [node.rvar]: i }); }
    else inner(node, e);
  };
  const inner = (node, e) => {
    if (node.per) e = { ...e, per: node.per };
    if (node.w) for (const [p, sh] of node.w) out.push({ name: p
      .replace(/\{L(\d+)(\+i)?\}/g, (m, st, pi) => String((e.blk || 0) * (e.per || 0) + Number(st) + (pi ? (e.i || 0) : 0)))
      .replace(/\{(\w+)\}/g, (m, k) => e[k] ?? m), shape: sh, dtype: "" });
    for (const c of (node.c || [])) visit(c, e);
    for (const b of (node.b || [])) for (const c of b.c) visit(c, e);
  };
  visit(n, env); return out;
}

/** 改所有權重名稱（例如多模態模型的語言模型前面多一層 prefix） */
export function renamePaths(n, fn) { walk(n, x => { if (x.w) x.w = x.w.map(([p, sh]) => [fn(p), sh]); }); }

/** 檢查圖的結構：回傳問題清單（新增架構時用 tools/check-archs.mjs 跑） */
export function validateGraph(g) {
  const errs = [];
  const KINDS = new Set(["io", "emb", "attn", "mlp", "norm", "rope", "sh", "mm", "sm", "ew", "layer"]);
  walk(g, n => {
    if (!["op", "grp", "res", "par"].includes(n.t)) errs.push(`未知的節點種類 ${n.t}`);
    if ((n.t === "op" || n.t === "grp") && !n.root && !n.label) errs.push("有節點沒有 label");
    if (n.kind && !KINDS.has(n.kind)) errs.push(`「${n.label}」的 kind = ${n.kind} 不在 ${[...KINDS].join(" ")} 裡`);
    if (n.w) for (const [p, sh] of n.w) {
      if (typeof p !== "string" || !p) errs.push(`「${n.label}」有沒有名稱的權重`);
      if (!Array.isArray(sh) || !sh.every(d => Number.isInteger(d) && d > 0)) errs.push(`權重 ${p} 的 shape ${JSON.stringify(sh)} 不是正整數`);
    }
    if (n.shape && !Array.isArray(n.shape)) errs.push(`「${n.label}」的 shape 不是陣列`);
    if (n.repeat && !n.badge && !n.rvar && n.c?.some(c => JSON.stringify(c).includes("{"))) errs.push(`「${n.label}」有 repeat 但沒有 rvar`);
  });
  const names = expectedTensors(g).map(t => t.name);
  const left = names.filter(x => /\{\w+\}/.test(x));
  if (left.length) errs.push(`有 ${left.length} 個 tensor 名稱的變數沒有代入，例如 ${left[0]}`);
  const seen = new Set(), dup = names.filter(x => seen.has(x) || !seen.add(x));
  if (dup.length) errs.push(`有 ${dup.length} 個重複的 tensor 名稱，例如 ${dup[0]}`);
  return errs;
}
