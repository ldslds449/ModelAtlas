/* 全站狀態（Svelte 5 runes）與主要動作：載入模型、切換分頁、在圖上定位、打開術語 */
import { SvelteMap } from "svelte/reactivity";
import { tick } from "svelte";
import { PRESETS, INFO } from "./presets.js";
import { toSpec, buildGraph } from "./model.js";
import { hfFetch, loadHeader, explain, setToken, repoInfo, weightSets } from "./hf.js";
import { configDtype } from "./tensors.js";
import { quantInfo, logicalize, quantizable, DTYPE_BITS } from "./quant.js";
import { expectedTensors } from "./graph/ir.js";
import { prod } from "./format.js";
import { fetchTrace, setTrace, traceIndex } from "./trace.js";
import { findInGraph, pOf } from "./graphSearch.js";

const store = (k, v) => { try { if (v == null) localStorage.removeItem(k); else localStorage.setItem(k, v); } catch (_) {} };
const read = k => { try { return localStorage.getItem(k); } catch (_) { return null; } };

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
  trace = $state.raw({ status: "idle", g: null });
  traceVer = $state(0);
  traceIds = $state.raw([]);
  /** 權重分頁：合併結構相同的層（預設全部列出） */
  tensorFold = $state(read("tensor_fold") === "1");
  /** 選好模型之後選的精度（quant.js SCHEMES 的 id）；null = 模型原本的精度。影響權重大小和記憶體估算 */
  precision = $state(null);
  /** 內建模型切到「即時讀取 Hugging Face」前先試連線：null | "checking" | "fail" */
  hfCheck = $state(null);
  /** 術語：hover 的 popover、drawer、總覽 */
  hover = $state.raw(null);
  drawer = $state(null);
  overview = $state(false);
  focusReq = $state.raw(null);
  token = $state(read("hf_token") || "");
  /** 讀取時遇到 401 / 403：{what:"config"|"weights", status}；畫面上會出現授權說明和 token 輸入框 */
  needAuth = $state.raw(null);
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
      return { ...t, dtype: qq ? q.short : (d || ""), inferred: true, quant: qq,
        bytes: n * (qq ? q.bpw : (DTYPE_BITS[d] ?? 16)) / 8 };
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

function applyConfig(cfg) {
  app.cfg = cfg; app.spec = null; app.graph = null;
  const msgs = [];
  try {
    const spec = toSpec(cfg);
    app.graph = buildGraph(spec);
    app.spec = spec;
    for (const w of spec.warnings) msgs.push({ kind: "warn", text: w });
    // 用內建的 config 時，如果模型檔有 note（有推測的數值），顯示出來
    const note = app.configSrc !== "hf" && INFO[app.id]?.note;
    if (note) msgs.push({ kind: "warn", title: "推測的 config", text: "官方還沒公開完整 config，部分欄位是推算或預設值。", detail: note });
  } catch (e) { msgs.push({ kind: "err", text: e.message }); }
  return msgs;
}
function reset(id) {
  app.id = id; app.open.clear(); app.mode = "default"; app.precision = null;
  app.header = null; app.needAuth = null; app.repo = null; app.weightSets = null; app.weightDir = ""; app.hfCheck = null;
}
const normId = id => id.trim().replace(/^https?:\/\/huggingface\.co\//, "").replace(/\/(tree|blob)\/.*$/, "").replace(/\/+$/, "");

/** 從 Hugging Face 讀 config.json 和 safetensors header；連不到時如果是內建範例就改用內建 config */
export async function loadModel(raw, dir = null) {
  const id = normId(raw);
  if (!id) return;
  reset(id);
  app.loading = true;
  app.headerErr = { kind: "loading" };
  app.msgs = [{ kind: "info", text: `正在讀取 ${id} 的 config.json…` }];
  let cfg = null, info = null; const msgs = [];
  // 先問 main 現在指向哪個 commit（和檔案清單）；失敗就照舊讀 main，錯誤交給下面讀 config 時處理
  try { info = await repoInfo(id); } catch (_) {}
  if (app.id !== id) return;
  const rev = info?.sha || "main";
  // 權重版本：指定的資料夾 > 根目錄 > 第一個子資料夾。子資料夾有自己的 config.json 時用它的（量化版本常改 quantization_config）
  const sets = weightSets(info?.files);
  if (sets) { app.weightSets = sets; app.weightDir = dir != null && sets.includes(dir) ? dir : sets.includes("") ? "" : sets[0] ?? ""; }
  const wd = app.weightDir;
  const cfgPath = wd && info.files.includes(wd + "/config.json") ? wd + "/config.json" : "config.json";
  try { cfg = await (await hfFetch(id, cfgPath, {}, rev)).json(); app.configSrc = "hf"; if (info?.sha) app.repo = { sha: info.sha, lastModified: info.lastModified }; }
  catch (e) {
    const auth = e.status === 401 || e.status === 403;
    if (auth) app.needAuth = { what: "config", status: e.status };
    // 內建模型連不到 HF：直接當成內建模型顯示（資料本來就準備好了），只留一行提示
    if (e.network && PRESETS[id]) {
      loadPreset(id);
      app.msgs = [{ kind: "info", text: "連不到 Hugging Face，改用內建資料。網路恢復後，可以在「資料來源」切換到「即時讀取 Hugging Face」。" }, ...app.msgs];
      return;
    }
    if (PRESETS[id]) { cfg = PRESETS[id]; app.configSrc = "fallback"; if (!e.network && !auth) msgs.push({ kind: "warn", text: explain(e, "config.json") + " 改用內建的 config。" }); }
    else { if (!auth) msgs.push({ kind: "err", text: explain(e, "config.json") }); app.configSrc = null; }
  }
  if (app.id !== id) return;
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

/** 內建範例：只有 config.json 的快照，不連 Hugging Face */
export function loadPreset(id) {
  reset(id);
  app.loading = false;
  app.configSrc = "preset";
  app.headerErr = { kind: "preset", text: "內建範例只有 config.json 的快照，沒有去 Hugging Face 讀 safetensors header。" };
  app.msgs = applyConfig(PRESETS[id]);
  loadTrace(id);
  setUrl(id);
}

function setUrl(id, dir = "") {
  try {
    const u = new URL(location.href);
    if (u.protocol.startsWith("http")) {
      u.searchParams.set("model", id);
      if (dir) u.searchParams.set("dir", dir); else u.searchParams.delete("dir");
      history.replaceState(null, "", u);
    }
  } catch (_) {}
}

async function loadTrace(id) {
  app.trace = { status: "loading", g: null };
  setTrace(id, null, null);
  const { g, err } = await fetchTrace(id);
  if (app.id !== id) return;
  setTrace(id, g, err);
  app.trace = { status: g ? "ok" : err, g };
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
  app.drawer = null; app.overview = false;
  await tick();
  const el = document.querySelector(`[data-gid="${hit.id}"]`);
  if (el) {
    el.scrollIntoView({ block: "center", inline: "center", behavior: "smooth" });
    el.classList.add("flash"); setTimeout(() => el.classList.remove("flash"), 1800);
  }
  return true;
}
export const canFind = (re, vision = false) => !!(re && findInGraph(app.graph, re, vision));

export function openTerm(id) { app.hover = null; app.drawer = id; }
