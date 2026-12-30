/* 全站狀態（Svelte 5 runes）與主要動作：載入模型、切換分頁、在圖上定位、打開術語 */
import { SvelteMap } from "svelte/reactivity";
import { tick } from "svelte";
import { INFO, MODELS, loadConfig } from "./presets.js";
import { hfFetch, loadHeader, withDecision, explain, setToken, repoInfo, weightSets } from "./hf.js";
import { configDtype } from "./tensors.js";
import { quantInfo, logicalize, quantizable, weightFormat, DTYPE_BITS, SCHEMES } from "./quant.js";
import { expectedTensors } from "./graph/ir.js";
import { prod } from "./format.js";
import { fetchTrace, setTrace, traceIndex, traceInfo } from "./trace.js";
import { findInGraph, pOf } from "./graphSearch.js";
import { isResearch } from "./research.js";
import { loadPage } from "./pages.svelte.js";

const store = (k, v) => { try { if (v == null) localStorage.removeItem(k); else localStorage.setItem(k, v); } catch (_) {} };
const read = k => { try { return localStorage.getItem(k); } catch (_) { return null; } };

/** 論文庫的預設：view = map（整理：心智圖和分類；topic 是打開的主題）| list（清單，topic 是篩選）| methods（研究中的方法）；only = key 只看重點論文 */
const LIB0 = { q: "", topic: "", tag: "", from: "", to: "", sort: "new", group: "year", only: "", view: "map" };
class App {
  id = $state("");
  cfg = $state.raw(null);
  spec = $state.raw(null);
  graph = $state.raw(null);
  /** safetensors header：{tensors, bytes, shards}；沒有讀到時是 null */
  header = $state.raw(null);
  /** 為什麼沒有 header：{kind:"preset"|"network"|"http"|"format"|"other"|"loading", text} */
  headerErr = $state.raw(null);
  /** 從 Hugging Face 讀的時候，固定讀的 commit：{sha, lastModified}；沒讀 HF 時是 null */
  repo = $state.raw(null);
  /** repo 裡的權重版本（資料夾清單，"" 是根目錄）和目前讀的是哪一個 */
  weightSets = $state.raw(null);
  weightDir = $state("");
  /** config 從哪來：hf（Hugging Face）、preset（內建範例）、fallback（連不到 HF，改用內建） */
  configSrc = $state(null);
  msgs = $state.raw([]);
  loading = $state(false);
  tab = $state("graph");
  /** 計算圖：高層 / 預設 / 全部展開，和個別方塊的展開狀態 */
  mode = $state("default");
  open = new SvelteMap();
  /** Trace：status = idle | loading | ok | notlisted | nofetch；ver 每次重畫加 1 */
  /** trace：status = loading / ok（有 trace）/ notlisted / nofetch；info 是 graphs/index.json 的資料（參數量、commit），
      g 是完整的 trace，打開 Trace 分頁時才讀（loadFullTrace） */
  trace = $state.raw({ status: "idle", info: null, g: null });
  traceVer = $state(0);
  traceIds = $state.raw([]);
  /** 權重分頁：合併結構相同的層（預設全部列出） */
  tensorFold = $state(read("tensor_fold") === "1");
  /** 選好模型之後選的精度（quant.js SCHEMES 的 id）；null = 模型原本的精度。影響權重大小和記憶體估算 */
  precision = $state(null);
  /** 記憶體估算的設定（摘要卡的「執行約需」和記憶體計算機共用）；ctx 為 null 時用預設長度 */
  mem = $state({ ctx: null, batch: 1, kvBits: 16 });
  /** 內建模型切到「即時讀取 Hugging Face」前先試連線：null | "checking" | "fail" */
  hfCheck = $state(null);
  /** 術語：hover 的 popover、drawer */
  hover = $state.raw(null);
  drawer = $state(null);
  /** 目前的頁面："home"（入口）| "graph"（模型計算圖）| "glossary"（術語百科）| "papers"（論文庫）| "trends"（最新趨勢） */
  page = $state("home");
  /** 內容頁選中的項目：術語百科 {term} 或 {cmp}（比較表）、論文庫 {paper} 或 {term}（研究中的方法）、最新趨勢 {trend}；空物件 = 該頁的首頁 */
  gSel = $state.raw({});
  /** 從入口頁帶進術語百科的搜尋字 */
  gq = $state("");
  /** 論文庫的檢視方式、主題、搜尋和篩選（寫在網址裡，可以分享）；預設值見 LIB0 */
  lib = $state({ ...LIB0 });
  focusReq = $state.raw(null);
  token = $state(read("hf_token") || "");
  /** 讀取時遇到 401 / 403：{what:"config"|"weights", status}；畫面上會出現授權說明和 token 輸入框 */
  needAuth = $state.raw(null);
  /** 換模型讀不到（需要授權或名稱打錯）時，原本在看的模型；授權說明旁邊可以一鍵回去 */
  back = $state.raw(null);
  remember = $state(!!read("hf_token"));

  /** 目前模型的 dtype（header 沒讀到時，從 config 推定） */
  get inferredDtype() { return configDtype(this.cfg); }
  /** 量化設定（config 的 quantization_config），沒有量化是 null */
  quant = $derived(quantInfo(this.cfg));
  /**
   * 權重清單（邏輯權重）：{name, shape, dtype, bytes, inferred, stored?, quant?}
   *  - 有 header：量化的 qweight / scales… 合併回原本的權重，shape 還原
   *  - 沒有 header：模板推算；dtype 依 config 推定（量化的 Linear 用量化格式）
   */
  tensors = $derived.by(() => {
    if (!this.graph && !this.header) return [];
    const exp = this.graph ? expectedTensors(this.graph) : [];
    if (this.header) return logicalize(this.header.tensors, this.quant, new Map(exp.map(t => [t.name, t.shape])), this.spec?.tie);
    const d = configDtype(this.cfg), q = this.quant;
    return exp.map(t => {
      const qq = quantizable(t.name, t.shape, q), n = prod(t.shape);
      const f = qq ? weightFormat(t.name, q) : null;
      return { ...t, dtype: f ? f.short : (d || ""), inferred: true, quant: qq,
        bytes: n * (f ? f.bpw : (DTYPE_BITS[d] ?? 16)) / 8 };
    });
  });
  pOf = (re, vision = false) => pOf(this.graph, re, vision);
}
export const app = new App();
setToken(app.token);

export function saveToken() {
  setToken(app.token);
  store("hf_token", app.remember && app.token ? app.token : null);
}
export function clearToken() { app.token = ""; app.remember = false; saveToken(); }
export function setTensorFold(v) { app.tensorFold = v; store("tensor_fold", v ? "1" : null); }

/* 畫圖的程式（各種架構模板）比較大，要看計算圖時才下載 */
let engine = null, engineJob = null;
export const loadEngine = () => engineJob ??= import("./model.js").then(m => { engine = m; }, e => { engineJob = null; throw e; });

function applyConfig(cfg) {
  app.cfg = cfg; app.spec = null; app.graph = null;
  const msgs = [];
  try {
    const spec = engine.toSpec(cfg);
    app.graph = engine.buildGraph(spec);
    app.spec = spec;
    for (const w of spec.warnings) msgs.push({ kind: "warn", text: w });
    // 用內建的 config 時，如果模型檔有 note（有推測的數值），顯示出來
    const note = app.configSrc !== "hf" && INFO[app.id]?.note;
    if (note) msgs.push({ kind: "warn", title: "推測的 config", text: "官方還沒公開完整 config，部分欄位是推算或預設值。", detail: note });
  } catch (e) { msgs.push({ kind: "err", text: e.message }); }
  return msgs;
}
let turn = 0;   // 第幾次換模型：下載回來時如果已經換成別的，就不要套用
function reset(id) {
  turn++;
  // 使用者換模型時切到計算圖頁；照網址打開時（fromHistory）由 openFromUrl 決定頁面
  if (!fromHistory) app.page = "graph";
  app.id = id; app.open.clear(); app.mode = "default"; app.precision = null;
  app.header = null; app.needAuth = null; app.back = null; app.repo = null; app.weightSets = null; app.weightDir = ""; app.hfCheck = null;
}
const normId = id => id.trim().replace(/^https?:\/\/huggingface\.co\//, "").replace(/\/(tree|blob)\/.*$/, "").replace(/\/+$/, "");

// 編輯距離：打錯一兩個字的名稱排最前面
function dist(a, b) {
  let prev = Array.from({ length: b.length + 1 }, (_, j) => j);
  for (let i = 1; i <= a.length; i++) {
    const cur = [i];
    for (let j = 1; j <= b.length; j++) cur[j] = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
    prev = cur;
  }
  return prev[b.length];
}
/** 內建清單裡名稱和 id 相近的模型（打錯字、少了組織名稱） */
export function nearModels(id, n = 5) {
  const q = id.toLowerCase(), tail = q.split("/").pop(), max = Math.max(3, Math.round(q.length * 0.3));
  return MODELS.map(m => { const x = m.id.toLowerCase(); return { id: m.id, d: Math.min(dist(q, x), dist(tail, x.split("/").pop())) }; })
    .filter(m => m.d <= max && m.id.toLowerCase() !== q).sort((x, y) => x.d - y.d).slice(0, n).map(m => m.id);
}

// 換模型失敗時，把原本在看的模型整個放回去（不要留一頁空白）
const KEEP = ["id", "cfg", "spec", "graph", "configSrc", "header", "headerErr", "repo", "weightSets", "weightDir", "precision", "mode"];
function snapshot() { return app.spec ? { ...Object.fromEntries(KEEP.map(k => [k, app[k]])), open: [...app.open] } : null; }
function restore(s) {
  for (const k of KEEP) app[k] = s[k];
  app.open.clear(); for (const [k, v] of s.open) app.open.set(k, v);
  app.needAuth = null; app.back = null; app.hfCheck = null; app.loading = false;
}

/** 回到換模型之前在看的模型（AuthPanel 的「回到…」） */
export function goBack() { if (app.back) { restore(app.back); app.msgs = []; quiet(() => setUrl(app.id, app.weightDir)); } }

/** 從 Hugging Face 讀 config.json 和 safetensors header；連不到時如果是內建範例就改用內建 config */
export async function loadModel(raw, dir = null) {
  const id = normId(raw);
  if (!id) return;
  const before = app.id !== id ? snapshot() : app.back;
  reset(id);
  app.loading = true;
  app.headerErr = { kind: "loading" };
  app.msgs = [{ kind: "info", text: `正在讀取 ${id} 的 config.json…` }];
  let cfg = null, info = null; const msgs = [];
  // 先問 main 現在指向哪個 commit（和檔案清單）；失敗就照舊讀 main，錯誤交給下面讀 config 時處理
  loadEngine().catch(() => {});
  try { info = await repoInfo(id); } catch (_) {}
  if (app.id !== id) return;
  const rev = info?.sha || "main";
  // 權重版本：指定的資料夾 > 根目錄 > 第一個子資料夾。子資料夾有自己的 config.json 時用它的（量化版本常改 quantization_config）
  const sets = weightSets(info?.files);
  if (sets) { app.weightSets = sets; app.weightDir = dir != null && sets.includes(dir) ? dir : sets.includes(INFO[id]?.weightDir) ? INFO[id].weightDir : sets.includes("") ? "" : sets[0] ?? ""; }
  const wd = app.weightDir;
  const cfgPath = wd && info.files.includes(wd + "/config.json") ? wd + "/config.json" : "config.json";
  try { cfg = await withDecision(id, await (await hfFetch(id, cfgPath, {}, rev)).json(), info?.files, rev); app.configSrc = "hf"; if (info?.sha) app.repo = { sha: info.sha, lastModified: info.lastModified }; }
  catch (e) {
    const auth = e.status === 401 || e.status === 403;
    if (auth) app.needAuth = { what: "config", status: e.status };
    // 內建模型連不到 HF：直接當成內建模型顯示（資料本來就準備好了），只留一行提示
    if (e.network && INFO[id]) {
      await loadPreset(id);
      if (app.id !== id) return;
      app.msgs = [{ kind: "info", text: "連不到 Hugging Face，改用內建資料。網路恢復後，可以按「用 Hugging Face 核對」讀實際權重檔。" }, ...app.msgs];
      return;
    }
    const own = INFO[id] ? await loadConfig(id).catch(() => null) : null;
    if (app.id !== id) return;
    if (own) { cfg = own; app.configSrc = "fallback"; if (!e.network && !auth) msgs.push({ kind: "warn", text: explain(e, "config.json") + " 改用內建的 config。" }); }
    else if (!auth) {
      // 讀不到：原本有在看的模型就放回去，錯誤訊息放上面；附上重試和名稱相近的內建模型
      if (app.id !== id) return;
      const err = { kind: "err", title: e.network ? "連不到 Hugging Face" : e.status === 404 ? "找不到 config.json" : "讀取失敗",
        text: explain(e, `${id} 的 config.json`), retry: e.network || !e.status ? id : null, near: nearModels(id, 4).filter(x => x !== before?.id).slice(0, 3) };
      if (before) { restore(before); err.text += `下面還是 ${before.id}。`; app.msgs = [err]; return; }
      // 一打開網址就讀不到（沒有上一個模型）：改開預設的內建模型，網址也換掉，重新整理不會再錯一次
      err.text += `下面先顯示內建的 ${DEFAULT_ID}。`; await quiet(() => loadPreset(DEFAULT_ID)); if (app.id !== DEFAULT_ID) return; app.msgs = [err, ...app.msgs]; return;
    } else { app.configSrc = null; app.back = before; }
  }
  if (app.id !== id) return;
  if (cfg) {
    try { await loadEngine(); if (INFO[id]) await loadConfig(id).catch(() => {}); }
    catch (_) { if (app.id === id) { app.loading = false; app.headerErr = null; app.msgs = [LOAD_ERR(id)]; } return; }
    if (app.id !== id) return;
  }
  if (cfg) msgs.push(...applyConfig(cfg)); else { app.cfg = null; app.spec = null; app.graph = null; }
  app.msgs = [...msgs, ...(cfg ? [{ kind: "info", text: "正在讀取 safetensors header…" }] : [])];
  loadTrace(id);
  setUrl(id, wd);
  if (!cfg) { app.headerErr = null; app.loading = false; app.msgs = msgs; return; }
  try {
    const h = await loadHeader(id, rev, info?.files, wd);
    if (app.id !== id) return;
    app.header = h; app.headerErr = null;
  } catch (e) {
    if (app.id !== id) return;
    if (e.status === 401 || e.status === 403) { app.needAuth = app.needAuth || { what: "weights", status: e.status }; app.headerErr = { kind: "auth" }; app.msgs = msgs; app.loading = false; return; }
    app.headerErr = e.network ? { kind: "network", text: "連不到 huggingface.co（可能是網路或瀏覽器擋住了外部連線）" }
      : e.format ? { kind: "format", text: explain(e, "safetensors header") }
      : e.status ? { kind: "http", text: explain(e, "safetensors header") }
      : { kind: "other", text: explain(e, "safetensors header") };
  }
  app.msgs = msgs;
  app.loading = false;
}

/** 內建模型切到 Hugging Face：先試連線，連不到就留在內建資料並說明原因（不清掉畫面再跳回來） */
export async function switchToHf(id) {
  app.hfCheck = "checking";
  try { await repoInfo(id); }
  catch (e) { if (e.network) { if (app.id === id) app.hfCheck = "fail"; return; } }
  if (app.id !== id) return;
  app.hfCheck = null;
  loadModel(id);
}

const LOAD_ERR = id => ({ kind: "err", title: "讀取失敗", text: `沒有讀到 ${id} 的資料，可能是網路斷線，或網站剛更新。重新整理後會再讀一次。`, reload: true });
/** 內建範例：只有 config.json 的快照，不連 Hugging Face。config 和畫圖的程式還沒下載時會先等它們（回傳的 promise 不會 reject） */
export function loadPreset(id) {
  reset(id);
  const mine = turn;
  app.configSrc = "preset";
  app.headerErr = { kind: "preset", text: "內建範例只有 config.json 的快照，沒有去 Hugging Face 讀 safetensors header。" };
  loadTrace(id);
  setUrl(id);
  const draw = () => { app.loading = false; app.msgs = applyConfig(INFO[id].config); };
  if (engine && INFO[id].config) { draw(); return Promise.resolve(); }
  app.loading = true; app.msgs = []; app.cfg = null; app.spec = null; app.graph = null;
  return Promise.all([loadEngine(), loadConfig(id)]).then(() => { if (mine === turn) draw(); }, () => { if (mine === turn) { app.loading = false; app.msgs = [LOAD_ERR(id)]; } });
}

/* 網址：model（+ dir、src=hf）決定看哪個模型；prec、tab、ctx、batch、kv 是畫面設定，可以整串貼給別人。
   換模型用 pushState（上一頁回到前一個模型），其他變動用 replaceState（不灌爆瀏覽紀錄）。 */
let fromHistory = false;
/** 改網址但不新增瀏覽紀錄（replaceState） */
function quiet(f) { const o = fromHistory; fromHistory = true; try { return f(); } finally { fromHistory = o; } }
export const DEFAULT_ID = "Qwen/Qwen2.5-0.5B";
// 模型 id 裡的斜線不要編成 %2F，網址才好讀、好貼
const href = u => u.href.replace(/%2F/gi, "/");
function setUrl(id, dir = "") {
  try {
    const u = new URL(location.href);
    if (!u.protocol.startsWith("http")) return;
    const prev = u.searchParams.get("model");
    u.searchParams.set("model", id);
    if (app.page === "graph") for (const k of ["page", ...SEL_KEYS, ...LIB_KEYS]) u.searchParams.delete(k);
    if (dir) u.searchParams.set("dir", dir); else u.searchParams.delete("dir");
    if (app.configSrc === "hf" && INFO[id] && !dir) u.searchParams.set("src", "hf"); else u.searchParams.delete("src");
    // 使用者換模型（包括從入口頁、術語百科第一次打開模型）時新增一筆歷史，上一頁才回得去；照網址打開時（fromHistory）只取代
    if (prev !== id && !fromHistory) {
      // 精度是上一個模型的設定，換模型時不帶過去；context、batch、分頁照留
      u.searchParams.delete("prec");
      history.pushState(null, "", href(u));
    } else history.replaceState(null, "", href(u));
  } catch (_) {}
}

/** 計算圖以外的頁面，和它們在網址裡的選取參數 */
const PAGES = ["glossary", "papers", "trends"], SEL_KEYS = ["term", "cmp", "paper", "trend", "area"];
const readLib = q => Object.fromEntries(Object.entries(LIB0).map(([k, d]) => [k, q.get(k) || d]));
const TABS = ["graph", "notes", "tensors", "trace"];
/** 把畫面設定寫進網址（App.svelte 的 $effect 呼叫）；預設值不寫，網址保持短 */
export function writeViewUrl() {
  try {
    const u = new URL(location.href);
    if (!u.protocol.startsWith("http") || u.searchParams.get("model") !== app.id) return;
    const v = { prec: app.precision, tab: app.tab !== "graph" ? app.tab : null, ctx: app.mem.ctx,
      batch: app.mem.batch > 1 ? app.mem.batch : null, kv: app.mem.kvBits !== 16 ? app.mem.kvBits : null };
    for (const [k, x] of Object.entries(v)) { if (x == null) u.searchParams.delete(k); else u.searchParams.set(k, String(x)); }
    if (href(u) !== location.href) history.replaceState(null, "", href(u));
  } catch (_) {}
}

/** 照網址打開模型並還原畫面設定：第一次載入和瀏覽器上一頁 / 下一頁共用。網址沒有指定模型時開 fallback */
export function openFromUrl() {
  let q;
  try { q = new URL(location.href).searchParams; } catch (_) { q = new URLSearchParams(); }
  const id = q.get("model"), dir = q.get("dir");
  const int = k => { const n = parseInt(q.get(k), 10); return Number.isFinite(n) && n > 0 ? n : null; };
  // 頁面：page=glossary 是術語百科（可以同時帶 model，給「只看目前模型」用）；有 model 是計算圖；都沒有是入口
  app.page = PAGES.includes(q.get("page")) ? q.get("page") : id ? "graph" : "home";
  const key = SEL_KEYS.find(k => q.get(k));
  app.gSel = key ? { [key]: q.get(key) } : {};
  if (app.page === "papers") app.lib = readLib(q);
  if (app.page === "glossary" && isResearch(app.gSel.term)) app.page = "papers";   // 移到論文庫的方法，舊網址照樣能開
  app.drawer = null;
  fromHistory = true;
  try {
    // 同一個模型（例如在術語百科裡按上一頁）不重新讀取
    const same = id && id === app.id && (dir ?? "") === (app.weightDir ?? "") && (app.cfg || app.loading);
    // 內建模型預設用內建資料（不連網）；指定了資料夾或 src=hf 才讀 Hugging Face
    if (same) {}
    else if (id && INFO[id] && !dir && q.get("src") !== "hf") loadPreset(id);
    else if (id) loadModel(id, dir);
  } finally { fromHistory = false; }
  // reset() 在 loadModel / loadPreset 一開始就同步跑完，這裡設定的值不會被蓋掉
  const prec = q.get("prec");
  app.precision = SCHEMES.some(m => m.id === prec) ? prec : null;
  app.tab = TABS.includes(q.get("tab")) ? q.get("tab") : "graph";
  app.mem.ctx = int("ctx");
  app.mem.batch = Math.min(256, int("batch") || 1);
  app.mem.kvBits = q.get("kv") === "8" ? 8 : 16;
}

async function loadTrace(id) {
  app.trace = { status: "loading", info: null, g: null };
  setTrace(id, null, null);
  const { info, err } = await traceInfo(id);
  if (app.id !== id) return;
  app.trace = { status: info ? "ok" : err, info, g: null };
  if (info && app.tab === "trace") loadFullTrace();
}
/** 讀取完整的 trace（大模型約 2 MB，所以打開 Trace 分頁時才讀） */
let fullFor = null;
export async function loadFullTrace() {
  const id = app.id, info = app.trace.info;
  if (!info || app.trace.g || fullFor === id) return;
  fullFor = id;
  const { g, err } = await fetchTrace(info);
  fullFor = null;
  if (app.id !== id || app.trace.info !== info) return;
  setTrace(id, g, err);
  app.trace = g ? { ...app.trace, g } : { status: err, info: null, g: null };
  app.traceVer++;
}
export async function loadTraceIndex() {
  try { app.traceIds = Object.keys(await traceIndex()); } catch (_) { app.traceIds = []; }
}

/** 在「計算圖」分頁找到 label 符合的方塊：展開上層、捲過去、閃一下 */
export async function focusGraph(re, vision = false) {
  const hit = findInGraph(app.graph, re, vision);
  if (!hit) return false;
  app.tab = "graph";
  for (const a of hit.anc) app.open.set(a, true);
  app.drawer = null;
  if (app.page !== "graph") goGraph();
  try { await loadPage("graph"); } catch (_) { return false; }   // 畫面會顯示「讀取失敗」
  await tick();
  const el = document.querySelector(`[data-gid="${hit.id}"]`);
  if (el) {
    el.scrollIntoView({ block: "center", inline: "center", behavior: "smooth" });
    el.classList.add("flash"); setTimeout(() => el.classList.remove("flash"), 1800);
  }
  return true;
}
export const canFind = (re, vision = false) => !!(re && findInGraph(app.graph, re, vision));

/** 打開術語：和目前頁面同一類的直接切過去（術語百科、論文庫的方法），其他情況用側邊抽屜 */
export function openTerm(id) {
  app.hover = null;
  if (app.page === "glossary" || (app.page === "papers" && isResearch(id))) openGlossary({ term: id }); else app.drawer = id;
}

/* ---------- 頁面切換（網址：沒有參數 = 入口、model= 計算圖、page=glossary / papers / trends 是內容頁） ---------- */
const VIEW_KEYS = ["prec", "tab", "ctx", "batch", "kv"];
function pushParams(set, push = true, state = null) {
  try {
    const u = new URL(location.href);
    if (!u.protocol.startsWith("http")) return;
    for (const [k, v] of Object.entries(set)) { if (v == null || v === "") u.searchParams.delete(k); else u.searchParams.set(k, v); }
    if (href(u) !== location.href) history[push ? "pushState" : "replaceState"](state, "", href(u));
  } catch (_) {}
}
export function goHome() {
  app.drawer = null; app.page = "home";
  pushParams(Object.fromEntries(["page", ...SEL_KEYS, ...LIB_KEYS, "model", "dir", "file", "src", ...VIEW_KEYS].map(k => [k, null])));
}
/** 回到計算圖：已經有模型就直接顯示，沒有就開預設的內建模型 */
export function goGraph() {
  app.drawer = null;
  if (!app.id || (!app.cfg && !app.loading)) { loadPreset(DEFAULT_ID); return; }
  app.page = "graph";
  pushParams({ page: null, ...NO_SEL, model: app.id });
  writeViewUrl();
}
const NO_SEL = Object.fromEntries(SEL_KEYS.map(k => [k, null]));
const LIB_KEYS = Object.keys(LIB0), NO_LIB = Object.fromEntries(LIB_KEYS.map(k => [k, null]));
const libParams = () => Object.fromEntries(LIB_KEYS.map(k => [k, app.lib[k] === LIB0[k] ? null : app.lib[k]]));
/** 打開內容頁的某一項；空物件是該頁的首頁 */
function openPage(page, sel) {
  app.drawer = null; app.hover = null;
  const here = app.page === page, cur = here ? app.gSel : {}, empty = s => !SEL_KEYS.some(k => s[k]);
  const same = here && SEL_KEYS.every(k => cur[k] === sel[k]);
  // 記住這一項離該頁首頁幾步：「← 目錄」照這個數字往回走，回到原本捲到的位置
  const prev = history.state?.tocDepth;
  const tocDepth = empty(sel) ? null : here && empty(cur) ? 1 : here && prev ? prev + 1 : null;
  app.page = page; app.gSel = sel;
  if (!same) pushParams({ ...NO_SEL, ...(page === "papers" && empty(sel) ? libParams() : NO_LIB), page, ...sel }, true, tocDepth ? { tocDepth } : null);
}
/** 術語百科：sel = {term} 或 {cmp}。還在研究階段的方法放在論文庫，會自動轉過去 */
export const openGlossary = (sel = {}) => openPage(isResearch(sel.term) ? "papers" : "glossary", sel);
/** 論文庫：sel = {term: 研究中的方法} 或空物件；lib 是檢視方式和篩選（沒寫的用預設值）。舊網址的 paper=<arXiv id> 會打開它所屬的主題 */
export function openPapers(sel = {}, lib = null) {
  if (lib) app.lib = { ...LIB0, ...lib };
  // 已經在論文庫首頁時，換主題也要能按上一頁回來
  if (lib && app.page === "papers" && !SEL_KEYS.some(k => app.gSel[k] || sel[k])) pushParams(libParams());
  else openPage("papers", sel);
}
/** 篩選改變時更新網址，不新增瀏覽紀錄 */
export function writeLibUrl() { if (app.page === "papers" && !SEL_KEYS.some(k => app.gSel[k])) pushParams(libParams(), false); }
/** 最新趨勢：sel = {trend} 會打開它的面向並捲到那一則，{area} 是一個面向，空物件是總覽 */
export const openTrends = (sel = {}) => openPage("trends", sel);
/** 「← 目錄」：從目錄點進來的就退回去（保留原本的捲動位置），否則打開目錄 */
export function backToToc() {
  const d = history.state?.tocDepth;
  if (d) history.go(-d); else openPage(app.page, {});
}
