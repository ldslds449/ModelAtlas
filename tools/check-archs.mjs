#!/usr/bin/env node
/*
 * 檢查架構模板：npm run check [-- 選項]
 *
 *   （沒有參數）              檢查所有模型檔（models/<org>/<name>.json）
 *   --id <org/name>          只檢查這個模型（可重複）
 *   --config <file.json>     檢查一份 config.json 或模型檔（還沒放進 models/ 時用）
 *   --header <file.json>     和 safetensors header 比對名稱與 shape：
 *                            可以是 header 的 JSON（{name: {dtype, shape}}），或 [{name, shape, dtype}]
 *   --hf <org/name>          直接從 Hugging Face 讀 config.json 和 safetensors header 比對（需要網路；HF_TOKEN 環境變數可選）
 *   --strict                 名稱對不上也算失敗（預設只列出來）
 *
 * 每個模型檢查：
 *   0. 模型檔的格式（id 和路徑一致、family、config…）
 *   1. toSpec / buildGraph 不丟錯
 *   2. validateGraph：節點種類、kind、權重 shape、{i} 變數都有代入、tensor 名稱不重複
 *   2b. 模型檔有 expect.params 時：模板參數量和它相差 < 0.5%（from = template 時要完全相同）
 *   3. 有 trace（public/graphs）時：模板參數量和 trace 的 num_params 相差 < 0.5%，權重 shape 的集合一致
 *   4. 有 header 時：量化的權重先合併回邏輯權重，再比對名稱、shape、參數量
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { loadModels } from "./models.mjs";
import { toSpec, buildGraph, paramsOf, expectedTensors } from "../src/lib/model.js";
import { compareTensors, isMtp } from "../src/lib/verify.js";
import { isUnusedTensor } from "../src/lib/summary.js";
import { validateGraph } from "../src/lib/graph/ir.js";
import { sideName } from "../src/lib/hf.js";
import { quantInfo, logicalize } from "../src/lib/quant.js";
import { TERMS, TERM_BY_ID } from "../src/lib/glossary.js";
import { COMPARISONS } from "../src/lib/comparisons.js";
import { TAGS, TAG_GROUPS, deadRules } from "../src/lib/paperTags.js";
import { PAPERS, PAPER_BY_ID, LIBRARY, LIB_BY_ID, TOPICS, RESEARCH } from "../src/lib/papers.js";
import { TRENDS, ALL as TREND_ALL, STAGES, AREAS } from "../src/lib/trends.js";
import { lintText, termTexts, plainWarnings } from "./glossary-style.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const GRAPHS = path.join(ROOT, "public/graphs");
const argv = process.argv.slice(2);
const opt = { ids: [], strict: false };
for (let i = 0; i < argv.length; i++) {
  const a = argv[i], v = () => argv[++i];
  if (a === "--id") opt.ids.push(v());
  else if (a === "--config") opt.config = v();
  else if (a === "--header") opt.header = v();
  else if (a === "--hf") opt.hf = v();
  else if (a === "--strict") opt.strict = true;
  else if (a === "-h" || a === "--help") { console.log(fs.readFileSync(fileURLToPath(import.meta.url), "utf8").split("*/")[0]); process.exit(0); }
  else { console.error(`不認得的參數 ${a}`); process.exit(2); }
}

const prod = s => s.reduce((a, b) => a * b, 1);
const fmt = n => n >= 1e9 ? (n / 1e9).toFixed(2) + "B" : n >= 1e6 ? (n / 1e6).toFixed(1) + "M" : String(n);
const C = { ok: s => `\x1b[32m${s}\x1b[0m`, bad: s => `\x1b[31m${s}\x1b[0m`, warn: s => `\x1b[33m${s}\x1b[0m`, dim: s => `\x1b[2m${s}\x1b[0m` };
const traceIdx = fs.existsSync(path.join(GRAPHS, "index.json")) ? JSON.parse(fs.readFileSync(path.join(GRAPHS, "index.json"), "utf8")) : {};
const shapeBag = list => { const m = new Map(); for (const sh of list) { const k = sh.join("x"); m.set(k, (m.get(k) || 0) + 1); } return m; };
const bagDiff = (a, b) => [...new Set([...a.keys(), ...b.keys()])].map(k => [k, (a.get(k) || 0) - (b.get(k) || 0)]).filter(([, d]) => d);
const normHeader = h => Array.isArray(h) ? h : Object.entries(h).filter(([k]) => k !== "__metadata__").map(([name, v]) => ({ name, shape: v.shape, dtype: v.dtype }));

async function hf(id, dir = "") {
  const H = process.env.HF_TOKEN ? { Authorization: `Bearer ${process.env.HF_TOKEN}` } : {};
  const url = f => `https://huggingface.co/${id}/resolve/main/${dir ? dir + "/" : ""}${f}`;
  const get = async (f, extra = {}) => { const r = await fetch(url(f), { headers: { ...H, ...extra } }); if (!r.ok) throw new Error(`${f}: HTTP ${r.status}`); return r; };
  const cfg = await (await get("config.json")).json();
  let files = ["model.safetensors"];
  const index = cfg.transformers_weights === "consolidated.safetensors.index.json"
    ? cfg.transformers_weights : "model.safetensors.index.json";
  try { files = [...new Set(Object.values((await (await get(index)).json()).weight_map))]; } catch (_) {}
  const tensors = [];
  for (const f of files) {
    const n = Number(new DataView(await (await get(f, { Range: "bytes=0-7" })).arrayBuffer()).getBigUint64(0, true));
    tensors.push(...normHeader(JSON.parse(await (await get(f, { Range: `bytes=8-${7 + n}` })).text())));
  }
  // 另外存的部分：Cloudflare Clef 的 joint_head.safetensors（名稱沒有前綴）；vllm-sr 的 readout.safetensors（模板命名為 readout.weight）和 vision/（MOBIUS-1 的視覺編碼器）
  for (const f of ["joint_head.safetensors", "readout.safetensors", "vision/model.safetensors"]) {
    try {
      const n = Number(new DataView(await (await get(f, { Range: "bytes=0-7" })).arrayBuffer()).getBigUint64(0, true));
      tensors.push(...normHeader(JSON.parse(await (await get(f, { Range: `bytes=8-${7 + n}` })).text())).map(t => ({ ...t, name: sideName(f, t.name) })));
    } catch (_) {}
  }
  return { cfg, tensors };
}

let failed = 0;
function check(id, cfg, header, expect = null) {
  const errs = [], warns = [], info = [];
  let s, g;
  try { s = toSpec(cfg); g = buildGraph(s); }
  catch (e) { console.log(`${C.bad("✗")} ${id}\n    ${C.bad(e.stack.split("\n").slice(0, 3).join("\n    "))}`); failed++; return; }
  warns.push(...s.warnings);
  errs.push(...validateGraph(g));
  const exp = expectedTensors(g), total = paramsOf(g);
  info.push(`架構 ${s.arch}（${s.family}），${exp.length} 個權重，${fmt(total)} 參數`);
  if (expect?.params) {
    const d = Math.abs(expect.params - total) / expect.params;
    if (expect.from === "template" ? expect.params !== total : d >= 0.005)
      errs.push(`模型檔的 expect.params = ${expect.params.toLocaleString()}（${expect.from || "?"}），模板算出 ${total.toLocaleString()}（差 ${(d * 100).toFixed(2)}%）`
        + (expect.from === "template" ? "。如果是刻意改了模板，請更新 expect.params" : ""));
    else info.push(`和 expect.params 一致（來源：${expect.from || "未註明"}）`);
  } else warns.push("模型檔沒有 expect.params，無法做回歸檢查");

  const tr = traceIdx[id] && JSON.parse(fs.readFileSync(path.join(GRAPHS, traceIdx[id].file), "utf8"));
  if (tr) {
    const d = Math.abs(tr.num_params - total) / tr.num_params;
    (d < 0.005 ? info : errs).push(`trace 參數 ${fmt(tr.num_params)}，模板 ${fmt(total)}（差 ${(d * 100).toFixed(2)}%）`);
    const diff = bagDiff(shapeBag(exp.map(t => t.shape)), shapeBag(Object.values(tr.params || {})));
    if (diff.length) (d < 0.005 ? warns : errs).push(`權重 shape 和 trace 不同：${diff.slice(0, 6).map(([k, n]) => `${k} ${n > 0 ? "多" : "少"} ${Math.abs(n)} 個`).join("、")}`);
    else info.push("權重 shape 和 trace 完全一致");
    const tn = new Set(Object.keys(tr.params || {})), miss = exp.filter(t => !tn.has(t.name)).length;
    if (miss) info.push(C.dim(`（${miss} 個名稱和 trace 的 runtime 命名不同；模板用 checkpoint 命名，這是正常的）`));
  } else info.push(C.dim("沒有 trace（public/graphs），跳過 trace 比對"));

  if (header) {
    const q = quantInfo(cfg);
    const all = logicalize(header, q, new Map(exp.map(t => [t.name, t.shape])), s.tie);
    const L = all.filter(t => !isUnusedTensor(t.name, s)), unused = all.length - L.length;
    if (unused) info.push(C.dim(`header 另有 ${unused} 個模型不使用的權重（${s.unused.join("、")}），不列入比對`));
    const { miss, extra, bad } = compareTensors(exp, L);
    const hp = L.filter(t => !isMtp(t.name)).reduce((a, t) => a + prod(t.shape), 0), d = Math.abs(hp - total) / hp;
    info.push(`header：${header.length} 個 tensor → ${L.length} 個邏輯權重${q ? `（${q.label}）` : ""}，${fmt(hp)} 參數（${hp}，可填 expect.params）`);
    (d < 0.005 ? info : errs).push(`header 參數和模板差 ${(d * 100).toFixed(2)}%`);
    if (bad.length) errs.push(`${bad.length} 個權重 shape 不同，例如 ${bad.slice(0, 3).map(t => `${t.name} 模板 ${t.exp} / 實際 ${t.real}`).join("；")}`);
    const nm = [miss.length && `模板有、header 沒有 ${miss.length} 個（例如 ${miss.slice(0, 2).map(t => t.name).join("、")}）`,
      extra.length && `header 有、模板沒有 ${extra.length} 個（例如 ${extra.slice(0, 2).map(t => t.name).join("、")}）`].filter(Boolean);
    if (nm.length) (opt.strict ? errs : warns).push("名稱：" + nm.join("；"));
    else info.push("header 的權重名稱和模板完全一致");
  }

  const ok = !errs.length;
  if (!ok) failed++;
  console.log(`${ok ? C.ok("✓") : C.bad("✗")} ${id}`);
  for (const x of info) console.log("    " + x);
  for (const x of warns) console.log("    " + C.warn("! " + x));
  for (const x of errs) console.log("    " + C.bad("✗ " + x));
}

if (opt.hf) {
  // models/ 已有這個模型時用模型檔的 config（可能補了 joint_head_config、decision_config 等 config.json 沒有的欄位）和 expect
  const local = loadModels().INFO[opt.hf];
  if (local) console.log(C.dim(`（使用 models/ 裡 ${opt.hf} 的 config 和 expect）`));
  try { const { cfg, tensors } = await hf(opt.hf, local?.weightDir); check(opt.hf, local?.config || cfg, tensors, local?.expect || null); }
  catch (e) { console.error(C.bad(`讀不到 ${opt.hf}：${e.message}`)); process.exit(2); }
} else if (opt.config) {
  const j = JSON.parse(fs.readFileSync(opt.config, "utf8"));
  const isModel = j.config && j.id;   // 模型檔或純 config.json
  const header = opt.header ? normHeader(JSON.parse(fs.readFileSync(opt.header, "utf8"))) : null;
  check(opt.ids[0] || (isModel ? j.id : path.basename(opt.config)), isModel ? j.config : j, header, isModel ? j.expect : null);
} else {
  const { MODELS, INFO, errors } = loadModels();
  const byFile = new Map(); for (const [f, e] of errors) byFile.set(f, [...(byFile.get(f) || []), e]);
  for (const [f, es] of byFile) { console.log(`${C.bad("✗")} ${f}`); for (const e of es) console.log("    " + C.bad("✗ " + e)); failed++; }
  const ids = opt.ids.length ? opt.ids : MODELS.map(m => m.id);
  const header = opt.header ? normHeader(JSON.parse(fs.readFileSync(opt.header, "utf8"))) : null;
  for (const id of ids) {
    if (!INFO[id]) { console.error(C.bad(`models/ 裡沒有 ${id}`)); failed++; continue; }
    check(id, INFO[id].config, header, INFO[id].expect);
  }
  if (!opt.ids.length) { checkGlossary(); checkReading(); }
}
// 論文庫和最新趨勢：連到的術語、論文、模型要存在，論文要有 arXiv 資料，用詞照用詞表
function checkReading() {
  const bad = [], stage = new Set(Object.keys(STAGES));
  const lint = (where, texts) => { for (const x of texts) for (const p of lintText(x)) bad.push(`${where}：${p}`); };
  for (const id of RESEARCH) if (!TERM_BY_ID.has(id)) bad.push(`research.js 的 RESEARCH：沒有術語 ${id}`);
  if (PAPER_BY_ID.size !== PAPERS.length) bad.push("papers.js：有重複的論文 id");
  for (const p of PAPERS) {
    if (!p.title) bad.push(`論文 ${p.id}：沒有標題，先跑 node tools/paper-meta.mjs`);
    for (const t of p.terms) if (!TERM_BY_ID.has(t)) bad.push(`論文 ${p.id}：沒有術語 ${t}`);
    lint(`論文 ${p.id}`, [p.name, p.one]);
  }
  // 分類：每篇論文剛好在一個分支
  const placed = TOPICS.flatMap(t => t.branches.flatMap(b => b.ids));
  for (const id of new Set(placed)) { if (!LIB_BY_ID.has(id)) bad.push(`paperMap.js：沒有論文 ${id}`); if (placed.filter(x => x === id).length > 1) bad.push(`paperMap.js：論文 ${id} 放了兩次`); }
  for (const p of LIBRARY) if (!p.topic) bad.push(`論文 ${p.id} ${p.name}：還沒分類，加進 paperMap.js 的某個分支`);
  for (const t of TOPICS) lint(`論文主題 ${t.id}`, [t.title, t.sum, ...t.branches.flatMap(b => [b.title, b.desc])]);
  // 標籤：id 不重複、規則都指得到論文、每個標籤至少三篇才值得留
  if (new Set(TAGS.map(t => t.id)).size !== TAGS.length) bad.push("paperTags.js：有重複的標籤 id");
  for (const r of deadRules(LIBRARY)) bad.push(`paperTags.js 的規則沒有指到任何論文：${r}`);
  for (const t of TAGS) if (LIBRARY.filter(p => p.tags.includes(t.id)).length < 3) bad.push(`標籤 ${t.name}：不到三篇`);
  lint("論文標籤", [...TAG_GROUPS.map(g => g.title), ...TAGS.map(t => t.name)]);
  for (const [a, [name, sum]] of Object.entries(AREAS)) { lint(`趨勢面向 ${a}`, [name, sum]); if (!TRENDS.some(t => t.area === a)) bad.push(`趨勢面向 ${a}：沒有任何趨勢`); }
  for (const t of TREND_ALL) {
    if (!stage.has(t.stage)) bad.push(`趨勢 ${t.id}：沒有階段 ${t.stage}`);
    if (!AREAS[t.area]) bad.push(`趨勢 ${t.id}：沒有面向 ${t.area}`);
    if (!t.sources.length) bad.push(`趨勢 ${t.id}：沒有來源`);
    for (const x of [...t.terms, ...t.count]) if (!TERM_BY_ID.has(x)) bad.push(`趨勢 ${t.id}：沒有術語 ${x}`);
    for (const x of t.papers) if (!PAPER_BY_ID.has(x)) bad.push(`趨勢 ${t.id}：沒有論文 ${x}`);
    for (const x of t.models) if (!fs.existsSync(path.join(ROOT, "models", x + ".json"))) bad.push(`趨勢 ${t.id}：沒有模型 ${x}`);
    lint(`趨勢 ${t.id}`, [t.title, t.one, t.why, t.now, t.open]);
  }
  if (bad.length) { console.log(`${C.bad("✗")} 論文庫、最新趨勢`); for (const b of bad) console.log("    " + C.bad("✗ " + b)); failed++; }
  else console.log(`${C.ok("✓")} 論文 ${LIBRARY.length} 篇（${PAPERS.filter(p => p.key).length} 篇重點）、趨勢 ${TRENDS.length} 則`);
}
// 術語：每一筆都要有「為什麼需要它」「優缺點」「用途」，有 diagram 的要真的有註冊，用詞照 tools/glossary-style.mjs
function checkGlossary() {
  const mapSrc = fs.readFileSync(path.join(ROOT, "src/components/diagrams/Diagram.svelte"), "utf8").match(/const MAP = \{([\s\S]*?)\};/)[1];
  const diagrams = new Set([...mapSrc.matchAll(/"?([\w-]+)"?\s*:/g)].map(m => m[1]));
  const bad = [];
  for (const t of TERMS) {
    const miss = ["plain", "uses", "tradeoff", "what"].filter(k => !t[k]);
    if (miss.length) bad.push(`${t.id}：缺 ${miss.join("、")}`);
    for (const [where, text] of termTexts(t)) for (const p of lintText(text)) bad.push(`${t.id}.${where}：${p}（用詞表見 tools/glossary-style.mjs）`);
    for (const d of [t.diagram || []].flat()) if (!diagrams.has(d)) bad.push(`${t.id}：diagram "${d}" 沒有在 Diagram.svelte 註冊`);
    for (const u of [t.source, ...(t.sources || []).map(x => x[1])]) if (u && !/^https?:\/\//.test(u)) bad.push(`${t.id}：來源不是網址：${u}`);
    for (const r of t.related || []) if (!TERM_BY_ID.has(r)) bad.push(`${t.id}：related 沒有術語 ${r}`);
  }
  // 比較表：術語 id 要存在、每列的格數和欄位一樣多、用詞照用詞表
  for (const c of COMPARISONS) {
    for (const d of [c.diagram || []].flat()) if (!diagrams.has(d)) bad.push(`比較表 ${c.id}：diagram "${d}" 沒有在 Diagram.svelte 註冊`);
    for (const r of c.rows) {
      if (r.term && !TERM_BY_ID.has(r.term)) bad.push(`比較表 ${c.id}：沒有術語 ${r.term}`);
      if (!r.term && !r.name) bad.push(`比較表 ${c.id}：有一列沒有 term 也沒有 name`);
      if (r.cells.length !== c.cols.length) bad.push(`比較表 ${c.id}：${r.term || r.name} 有 ${r.cells.length} 格，欄位有 ${c.cols.length} 個`);
    }
    for (const st of c.evolution?.steps || []) {
      if (st.term && !TERM_BY_ID.has(st.term)) bad.push(`比較表 ${c.id} 的演進：沒有術語 ${st.term}`);
      if (!st.term && !st.name) bad.push(`比較表 ${c.id} 的演進：有一步沒有 term 也沒有 name`);
      for (const p of lintText([st.name || "", st.why].join(" "))) bad.push(`比較表 ${c.id} 的演進：${p}`);
    }
    for (const p of lintText(c.evolution?.now || "")) bad.push(`比較表 ${c.id} 的演進：${p}`);
    for (const text of [c.title, c.intro, ...c.cols, ...c.rows.flatMap(r => [r.name || "", ...r.cells])]) for (const p of lintText(text)) bad.push(`比較表 ${c.id}：${p}`);
  }
  const warns = TERMS.flatMap(t => plainWarnings(t).map(w => `${t.id}：${w}`));
  const noFig = TERMS.filter(t => !t.diagram).map(t => t.id);
  if (bad.length) { console.log(`${C.bad("✗")} 術語`); for (const b of bad) console.log("    " + C.bad("✗ " + b)); failed++; }
  else console.log(`${C.ok("✓")} 術語 ${TERMS.length} 筆` + (noFig.length ? C.dim(`（沒有圖解：${noFig.join(", ")}）`) : ""));
  for (const w of warns) console.log("    " + C.warn("! " + w));
}

console.log(failed ? C.bad(`\n${failed} 項沒通過`) : C.ok("\n全部通過"));
process.exit(failed ? 1 : 0);
