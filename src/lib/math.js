/*
 * 術語說明裡的數學式：用 LaTeX 寫，KaTeX 轉成 HTML。
 *   $...$    行內，例如 "每組 $n_h / n_{kv}$ 個 head"
 *   $$...$$  獨立一行（置中）
 *   \$       真的要顯示錢字號時
 * 寫在 JS 字串裡時反斜線要寫兩次（"\\frac{a}{b}"），或用 String.raw`...`。
 * 寫錯的式子不會讓頁面壞掉：KaTeX 會把原文用紅字顯示出來。
 */
import katex from "katex";

const cache = new Map();
/** LaTeX → HTML 字串（有快取） */
export function tex(src, display = false) {
  const k = (display ? "D" : "I") + src;
  let h = cache.get(k);
  if (h == null) {
    h = katex.renderToString(src, { displayMode: display, throwOnError: false, strict: "ignore", output: "htmlAndMathml" });
    cache.set(k, h);
  }
  return h;
}

/** 把文字切成 [{text} | {math, display}]；沒有 $ 時原樣回傳一段 */
export function splitMath(text) {
  const s = String(text ?? "");
  if (!s.includes("$")) return [{ text: s }];
  const out = [], re = /\$\$([\s\S]+?)\$\$|(?<!\\)\$((?:\\\$|[^$])+?)\$/g;
  let last = 0;
  for (const m of s.matchAll(re)) {
    if (m.index > last) out.push({ text: s.slice(last, m.index) });
    out.push(m[1] != null ? { math: m[1].trim(), display: true } : { math: m[2].trim(), display: false });
    last = m.index + m[0].length;
  }
  if (last < s.length) out.push({ text: s.slice(last) });
  return out.map(p => p.text != null ? { text: p.text.replace(/\\\$/g, "$") } : p);
}
export const hasMath = text => /(?<!\\)\$/.test(String(text ?? ""));
