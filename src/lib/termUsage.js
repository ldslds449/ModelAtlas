/*
 * 每個技術有哪些內建模型在用（術語頁的「用到的內建模型」、百科首頁的「依技術找模型」）。
 *
 * 判斷用 glossary.js 的 applies(s)，但它的目的是「看這個模型時要不要解釋這個術語」，有些比較寬。所以：
 *   - 幾乎每個模型都成立的（residual、prefill…）列出來沒有意義，自動略過（EVERY）
 *   - 有些從 config 看不準，或規則只涵蓋一部分模型，列出來會漏：寫在 SKIP
 *   - 有些要用更嚴格的條件：寫在 STRICT，會取代 applies
 *   - 有些有專屬的方塊：寫在 ON_GRAPH，計算圖上畫了那個方塊就算有用到，新的架構才不會漏掉
 * 新增術語時多半不用改這裡；加了新的架構，畫出上面這些方塊就會自動列進來。
 */
import { TERMS, applies } from "./glossary.js";
import { buildGraph, toSpec } from "./model.js";
import { walk } from "./graph/ir.js";
import { pickerFamily } from "./modelData.js";
import { isResearch } from "./research.js";

const EVERY = 0.9;
const SKIP = new Set(["attention", "global-attention", "kvcache", "rope", "glu", "muon", "projector", "clip-siglip", "early-fusion", "aux-free-balance", "ep", "tokenizer", "safetensors"]);
const STRICT = {
  gqa: s => !s.mla && s.nkv > 1 && s.nkv < s.nh,
  tied: s => s.tie === true,
  mtp: s => s.mtp > 0,                       // Gemma 4 的 MTP 是另外的草稿模型，不在模型裡
  "partial-rope": s => s.rotaryDim != null && s.rotaryDim < s.hd,
  qknorm: s => !!s.qkNorm || s.family === "qwen4" || (s.family === "inkling" && !s.v2),
  quant: s => !!s.qm,
  fp4: s => /fp4|modelopt/.test(s.qm || ""), // modelopt：和 nvfp4 的規則一致
};
// 術語自己的 find（在圖上找方塊的規則）夠專屬的，直接拿來用；後面的是另外的標籤
const own = id => TERMS.find(t => t.id === id).find;
const ON_GRAPH = {
  ...Object.fromEntries(["mla", "gdn", "dsa", "compressed-attn", "mhc", "gr", "ngram", "softcap"].map(id => [id, [own(id)]])),
  "attention-sink": [own("attention-sink"), /^Attention sink$/], "gated-attn": [/^輸出閘門$/, /^output gate/], "residual-scaling": [/^× residual scale/], attnres: [/^Attention Residual/], "latent-moe": [/^Latent MoE/],
};
// 這些類別要連官方量化版一起列；其他類別只列原始模型，量化版的結構都一樣
const WEIGHTS = new Set(["量化", "精度與檔案格式"]);

/** {術語 id: {n: 模型數, groups: [[系列, [模型 id]]]}}，只有列得出來的術語 */
export function termUsage(models, variants) {
  const quantized = new Set(Object.values(variants).flat());
  // 「ModelAtlas/…」是示意用的草稿器，不是真的模型
  const list = models.flatMap(m => { try { const s = toSpec(m.config); return s.draft || s.family === "draft-reference" ? [] : [{ m, s, draft: s.family === "draft" }]; } catch (_) { return []; } });
  const out = {};
  const labels = s => { const l = new Set(); try { walk(buildGraph(s), n => n.label && l.add(n.label)); } catch (_) {} return [...l]; };
  for (const x of list) if (!x.draft) x.labels = labels(x.s);
  for (const t of TERMS) {
    if (isResearch(t.id) || SKIP.has(t.id)) continue;
    // 草稿模型只列在 speculative decoding 的術語底下
    const pool = list.filter(x => (t.cat === "Speculative decoding" || !x.draft) && (WEIGHTS.has(t.cat) || !quantized.has(x.m.id)));
    const hit = pool.filter(({ s, labels }) => (STRICT[t.id] ? STRICT[t.id](s) : applies(t, s)) || ON_GRAPH[t.id]?.some(re => labels?.some(l => re.test(l))));
    if (!hit.length || !STRICT[t.id] && hit.length > pool.length * EVERY) continue;
    const g = new Map();
    for (const { m } of hit) { const { title } = pickerFamily(m.family); g.has(title) ? g.get(title).push(m.id) : g.set(title, [m.id]); }
    out[t.id] = { n: hit.length, groups: [...g] };
  }
  return out;
}
