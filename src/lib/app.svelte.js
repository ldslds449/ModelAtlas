/* 全站狀態（Svelte 5 runes）與主要動作：載入模型、切換分頁、在圖上定位、打開術語 */
import { SvelteMap } from "svelte/reactivity";
import { tick } from "svelte";
import { PRESETS, INFO, MODELS } from "./presets.js";
import { toSpec, buildGraph } from "./model.js";
import { hfFetch, loadHeader, loadGguf, explain, setToken, repoInfo, weightSets, parseRef, weightForPath } from "./hf.js";
import { ggufSets, defaultGguf, ggufLogical, ggufConfig, ggufHeader, readGguf, fileRead, shardCount } from "./gguf.js";
import { configDtype } from "./tensors.js";
import { quantInfo, logicalize, quantizable, DTYPE_BITS, SCHEMES } from "./quant.js";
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
  /** 權重檔 header：{tensors, bytes, shards}；GGUF 另有 gguf:{version, meta, base} 和 quant；沒有讀到時是 null */
  header = $state.raw(null);
  /** 為什麼沒有 header：{kind:"preset"|"network"|"http"|"format"|"other"|"loading", text} */
  headerErr = $state.raw(null);
  /** 從 Hugging Face 讀的時候，固定讀的 commit：{sha, lastModified}；沒讀 HF 時是 null */
  repo = $state.raw(null);
  /** repo 裡的權重版本 [{key, label, files?}] 和目前讀的是哪一個（key）：
   *  safetensors 是資料夾（"" 是根目錄），GGUF 是檔案路徑（分片時是第一片，有 files） */
  weightSets = $state.raw(null);
  weightDir = $state("");
  /** config 從哪來：hf（Hugging Face）、preset（內建範例）、fallback（連不到 HF，改用內建）、local（本機的 GGUF 檔） */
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
  /** 記憶體估算的設定（摘要卡的「執行約需」和記憶體計算機共用）；ctx 為 null 時用預設長度 */
  mem = $state({ ctx: null, batch: 1, kvBits: 16 });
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
  /** 換模型讀不到（需要授權或名稱打錯）時，原本在看的模型；授權說明旁邊可以一鍵回去 */
  back = $state.raw(null);
  remember = $state(!!read("hf_token"));

  /** 目前模型的 dtype（header 沒讀到時，從 config 推定） */
  get inferredDtype() { return configDtype(this.cfg); }
  /** 量化設定：GGUF 用 header 裡實際的 ggml 型別，其他用 config 的 quantization_config；沒有量化是 null */
  quant = $derived(this.header?.quant ?? quantInfo(this.cfg));
  /**
   * 權重清單（邏輯權重）：{name, shape, dtype, bytes, inferred, stored?, quant?}
   *  - 有 header：量化的 qweight / scales… 合併回原本的權重，shape 還原
   *  - 沒有 header：模板推算；dtype 依 config 推定（量化的 Linear 用量化格式）
   */
  tensors = $derived.by(() => {
    if (!this.graph && !this.header) return [];
    const exp = this.graph ? expectedTensors(this.graph) : [];
    const expMap = new Map(exp.map(t => [t.name, t.shape]));
    // GGUF：llama.cpp 的名稱（blk.N.attn_q.weight）換成 Transformers 的，合併存的 experts 依模板拆開
    if (this.header?.gguf) return ggufLogical(this.header.tensors, this.header.gguf.meta["general.architecture"], expMap);
    if (this.header) return logicalize(this.header.tensors, this.quant, expMap, this.spec?.tie);
    const d = configDtype(this.cfg), q = this.quant;
    return exp.map(t => {
      const qq = quantizable(t.name, t.shape, q), n = prod(t.shape);
      const expertBpw = qq && q.expertBpw && /\.experts\.\d+\./.test(t.name) ? q.expertBpw : null;
      return { ...t, dtype: expertBpw ? "FP4" : qq ? q.short : (d || ""), inferred: true, quant: qq,
        bytes: n * (qq ? expertBpw ?? q.bpw : (DTYPE_BITS[d] ?? 16)) / 8 };
    });
  });
  /**
   * GGUF：每種權重實際的 ggml 型別（計算圖上的權重標記用），key 是層號 / expert 編號換成 N 的名稱：{dtype: "Q4_K/Q6_K", quant}。
   * 同一種權重在不同層可能不同（Q4_K_M 有些層的 ffn_down 用 Q6_K），全部列出。不是 GGUF 時是 null
   */
  ggufTypes = $derived.by(() => {
    if (!this.header?.gguf) return null;
    const m = new Map();
    for (const t of this.tensors) { const k = ggufPattern(t.name); if (!m.has(k)) m.set(k, new Set()); m.get(k).add(t.dtype); }
    return new Map([...m].map(([k, ds]) => [k, { dtype: [...ds].join("/"), quant: [...ds].some(d => !/^(F32|F16|BF16|F64|I\d+)$/.test(d)) }]));
  });
  pOf = (re, vision = false) => pOf(this.graph, re, vision);
}
/** 權重名稱的模式：層號、expert 編號（和計算圖上的 {i}、{e} 這類變數）都換成 N */
export const ggufPattern = p => p.replace(/\{[^}]+\}/g, "N").replace(/\.\d+(?=\.|$)/g, ".N");
export const app = new App();
setToken(app.token);

export function saveToken() {
  setToken(app.token);
  store("hf_token", app.remember && app.token ? app.token : null);
}
export function clearToken() { app.token = ""; app.remember = false; saveToken(); }
export function setTensorFold(v) { app.tensorFold = v; store("tensor_fold", v ? "1" : null); }

/** extra：加到 spec 上的欄位（GGUF 的量化資訊 gguf，給術語卡判斷用） */
function applyConfig(cfg, extra = {}) {
  app.cfg = cfg; app.spec = null; app.graph = null;
  const msgs = [];
  try {
    const spec = Object.assign(toSpec(cfg), extra);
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
  app.header = null; app.needAuth = null; app.back = null; app.repo = null; app.weightSets = null; app.weightDir = ""; app.hfCheck = null;
}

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

/** 讀不到模型：原本有在看的模型就放回去，錯誤訊息放上面 */
function failLoad(err, before) {
  if (before) { restore(before); err.text += `下面還是 ${before.id}。`; app.msgs = [err]; return; }
  // 一打開網址就讀不到（沒有上一個模型）：改開預設的內建模型，網址也換掉，重新整理不會再錯一次
  quiet(() => loadPreset(DEFAULT_ID)); err.text += `下面先顯示內建的 ${DEFAULT_ID}。`; app.msgs = [err, ...app.msgs];
}

/**
 * GGUF 畫計算圖用的 config，依序試（要能讀出架構才用；有些 GGUF repo 的 config.json 只有 model_type）：
 *   repo 裡的 config.json > 原始模型（base_model）的 config.json > 內建的原始模型 config > GGUF metadata 拼出的 config
 * where：顯示用的「這個 GGUF repo」或「這個 GGUF 檔」。回傳 {cfg, note}；都不行時 cfg 是 null；換了模型時回傳 null
 */
async function ggufCfg(id, h, base, ownConfig, where) {
  const tries = [
    ownConfig && (async () => [await ownConfig(), null]),
    base && (async () => [await (await hfFetch(base, "config.json")).json(), `${where}沒有可用的 config.json，計算圖用原始模型 ${base} 的 config 畫。`]),
    base && PRESETS[base] && (async () => [PRESETS[base], `${where}沒有可用的 config.json，計算圖用內建的原始模型 ${base} 的 config 畫。`]),
    async () => {
      const c = ggufConfig(h.gguf.meta, h.tensors);
      if (!c) throw new Error("unsupported");
      return [c, `${where}沒有可用的 config.json${base ? `，原始模型 ${base} 的 config 也讀不到（可能需要授權或連網）` : ""}，計算圖用 GGUF metadata 拼出的 config 畫（llama.cpp 架構 ${h.gguf.meta["general.architecture"]} → ${c.model_type}）。RoPE scaling 等細節可能不完整。`];
    },
  ].filter(Boolean);
  for (const t of tries) {
    try { const [cfg, note] = await t(); toSpec(cfg); return app.id === id ? { cfg, note } : null; } catch (_) {}
    if (app.id !== id) return null;
  }
  return { cfg: null };
}
const noCfg = (label, where, base, h) => ({ kind: "err", title: "找不到 config",
  text: `${label} 讀到了，但${where}沒有可用的 config.json，${base ? `原始模型 ${base} 的 config.json 也讀不到（可能需要授權）` : "也沒有寫原始模型（base_model）"}，GGUF 的架構「${h.gguf.meta["general.architecture"]}」也還不能從 metadata 推算，所以畫不出計算圖。` });
function showGguf(h, cfg, note, extra = []) {
  const msgs = applyConfig(cfg, { gguf: h.quant });
  if (note) msgs.unshift({ kind: "info", text: note });
  app.header = h; app.headerErr = null;
  app.msgs = [...extra, ...msgs];
  app.loading = false;
}

/** Hugging Face 上的 GGUF：先讀 header（實際的 tensor 和量化），再找 config（ggufCfg） */
async function loadGgufModel(id, info, rev, gg, before, extra = []) {
  app.msgs = [{ kind: "info", text: `正在讀取 GGUF header（${gg.label}）…` }];
  let h;
  try { h = await loadGguf(id, gg.files, rev); }
  catch (e) {
    if (app.id !== id) return;
    app.loading = false;
    if (e.status === 401 || e.status === 403) {
      app.needAuth = { what: "weights", status: e.status }; app.configSrc = null; app.back = before;
      app.cfg = null; app.spec = null; app.graph = null; app.headerErr = null; app.msgs = []; return;
    }
    return failLoad({ kind: "err", title: e.network ? "連不到 Hugging Face" : "讀取 GGUF 失敗", text: explain(e, `${gg.label} 的 GGUF header`) + "。",
      retry: e.network || !e.status ? id : null }, before);
  }
  if (app.id !== id) return;
  const dir = gg.key.includes("/") ? gg.key.replace(/\/[^/]*$/, "") : "";
  const own = [dir && dir + "/config.json", "config.json"].find(p => p && info.files.includes(p));
  const base = [info.baseModel, h.gguf.base].find(b => b && b !== id);
  const r = await ggufCfg(id, h, base, own && (async () => (await hfFetch(id, own, {}, rev)).json()), "這個 GGUF repo ");
  if (!r) return;
  if (!r.cfg) return failLoad(noCfg(gg.label, "這個 GGUF repo ", base, h), before);
  app.configSrc = "hf";
  if (info.sha) app.repo = { sha: info.sha, lastModified: info.lastModified };
  showGguf(h, r.cfg, r.note, extra);
  loadTrace(id);
  setUrl(id, gg.key);
}

/**
 * 本機的 GGUF 檔（拖曳或選檔）：只在瀏覽器裡讀檔案開頭的 header，不會上傳。
 * 分片的模型要一次選全部分片；選了好幾個模型時只讀第一個。網址不記錄（重新整理回到原本的模型）
 */
export async function loadLocalGguf(fileList) {
  const files = [...fileList].filter(f => /\.gguf$/i.test(f.name));
  const sets = ggufSets(files.map(f => f.name));
  if (!sets.length) {
    app.msgs = [{ kind: "err", title: "沒有可以讀的 GGUF 檔", text: files.length ? "選的是 mmproj 這類附屬檔，沒有主模型的權重。" : "請選 .gguf 檔（分片的模型要一次選全部分片）。" }, ...app.msgs.filter(m => m.kind !== "err")];
    return;
  }
  const gg = sets[0], byName = new Map(files.map(f => [f.name, f]));
  const id = gg.label.replace(/（\d+ 個分片）$/, "");
  const before = snapshot();
  reset(id);
  app.loading = true; app.headerErr = { kind: "loading" };
  app.msgs = [{ kind: "info", text: `正在讀取本機檔案 ${gg.label} 的 header…` }];
  const extra = [];
  const want = shardCount(gg.files[0]);
  if (gg.files.length < want) extra.push({ kind: "warn", title: "分片不齊", text: `${id} 有 ${want} 個分片，只選了 ${gg.files.length} 個；權重表和大小只算選了的分片。` });
  if (sets.length > 1) extra.push({ kind: "warn", text: `一次只讀一個模型，其他檔案（${sets.slice(1).map(s => s.label).join("、")}）沒有讀。` });
  let h;
  try { h = ggufHeader(await Promise.all(gg.files.map(n => readGguf(fileRead(byName.get(n))))), gg.files); }
  catch (e) {
    if (app.id !== id) return;
    return failLoad({ kind: "err", title: "讀取 GGUF 失敗", text: `${id}：${e.message}。` }, before);
  }
  if (app.id !== id) return;
  const base = h.gguf.base;
  const r = await ggufCfg(id, h, base, null, "這個 GGUF 檔");
  if (!r) return;
  if (!r.cfg) return failLoad(noCfg(gg.label, "這個 GGUF 檔", base, h), before);
  app.configSrc = "local";
  app.weightSets = [{ key: gg.key, label: gg.label, files: gg.files }]; app.weightDir = gg.key;
  showGguf(h, r.cfg, r.note, extra);
  loadTrace(id);
}

/** 回到換模型之前在看的模型（AuthPanel 的「回到…」） */
export function goBack() { if (app.back) { restore(app.back); app.msgs = []; quiet(() => setUrl(app.id, app.weightDir)); } }

/** 從 Hugging Face 讀 config.json 和 safetensors header；連不到時如果是內建範例就改用內建 config */
export async function loadModel(raw, dir = null) {
  const ref = parseRef(raw), id = ref.id;
  if (!id) return;
  // 輸入裡帶了子資料夾或檔案（org/name/Q4_K_M、.../tree/main/sub）：當成要看的權重版本
  if (dir == null && ref.path) dir = ref.path;
  const before = app.id !== id ? snapshot() : app.back;
  reset(id);
  app.loading = true;
  app.headerErr = { kind: "loading" };
  app.msgs = [{ kind: "info", text: `正在讀取 ${id} 的 config.json…` }];
  let cfg = null, info = null, pathNote = null; const msgs = [];
  // 先問 main 現在指向哪個 commit（和檔案清單）；失敗就照舊讀 main，錯誤交給下面讀 config 時處理
  try { info = await repoInfo(id); } catch (_) {}
  if (app.id !== id) return;
  const rev = info?.sha || "main";
  // 權重版本：指定的 > 根目錄 > 第一個子資料夾 > GGUF（預設 Q4_K_M）。子資料夾有自己的 config.json 時用它的（量化版本常改 quantization_config）
  if (info) {
    const dirs = weightSets(info.files), ggs = ggufSets(info.files);
    app.weightSets = [...dirs.map(d => ({ key: d, label: d ? d + "/" : "根目錄" })), ...ggs.map(g => ({ key: g.key, label: g.label, files: g.files, quant: g.quant }))];
    const want = dir ? weightForPath(app.weightSets, dir, defaultGguf) : null;
    app.weightDir = want ?? (dirs.includes("") ? "" : dirs[0] ?? defaultGguf(ggs) ?? "");
    if (dir && want == null) pathNote = { kind: "warn", text: app.weightSets.length
      ? `${id} 裡的「${dir}」沒有 safetensors 或 GGUF 權重，改讀「${app.weightSets.find(w => w.key === app.weightDir)?.label ?? app.weightDir}」。其他版本可以從上面的「權重版本」選單切換。`
      : `${id} 裡沒有找到權重檔，「${dir}」先略過。` };
  }
  const wd = app.weightDir;
  const gg = app.weightSets?.find(w => w.key === wd && w.files);
  if (gg) return loadGgufModel(id, info, rev, gg, before, pathNote ? [pathNote] : []);
  if (pathNote) msgs.push(pathNote);
  const cfgPath = wd && info.files.includes(wd + "/config.json") ? wd + "/config.json" : "config.json";
  try { cfg = await (await hfFetch(id, cfgPath, {}, rev)).json(); app.configSrc = "hf"; if (info?.sha) app.repo = { sha: info.sha, lastModified: info.lastModified }; }
  catch (e) {
    const auth = e.status === 401 || e.status === 403;
    if (auth) app.needAuth = { what: "config", status: e.status };
    // 內建模型連不到 HF：直接當成內建模型顯示（資料本來就準備好了），只留一行提示
    if (e.network && PRESETS[id]) {
      loadPreset(id);
      app.msgs = [{ kind: "info", text: "連不到 Hugging Face，改用內建資料。網路恢復後，可以按「用 Hugging Face 核對」讀實際權重檔。" }, ...app.msgs];
      return;
    }
    if (PRESETS[id]) { cfg = PRESETS[id]; app.configSrc = "fallback"; if (!e.network && !auth) msgs.push({ kind: "warn", text: explain(e, "config.json") + " 改用內建的 config。" }); }
    else if (!auth) {
      // 讀不到：原本有在看的模型就放回去，錯誤訊息放上面；附上重試和名稱相近的內建模型
      if (app.id !== id) return;
      return failLoad({ kind: "err", title: e.network ? "連不到 Hugging Face" : e.status === 404 ? "找不到 config.json" : "讀取失敗",
        text: explain(e, `${id} 的 config.json`), retry: e.network || !e.status ? id : null, near: nearModels(id, 4).filter(x => x !== before?.id).slice(0, 3) }, before);
    } else { app.configSrc = null; app.back = before; }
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

/* 網址：model（+ dir、src=hf）決定看哪個模型；prec、tab、ctx、batch、kv 是畫面設定，可以整串貼給別人。
   換模型用 pushState（上一頁回到前一個模型），其他變動用 replaceState（不灌爆瀏覽紀錄）。 */
let fromHistory = false;
/** 改網址但不新增瀏覽紀錄（replaceState） */
function quiet(f) { const o = fromHistory; fromHistory = true; try { f(); } finally { fromHistory = o; } }
export const DEFAULT_ID = "Qwen/Qwen2.5-0.5B";
// 模型 id 裡的斜線不要編成 %2F，網址才好讀、好貼
const href = u => u.href.replace(/%2F/gi, "/");
function setUrl(id, dir = "") {
  try {
    const u = new URL(location.href);
    if (!u.protocol.startsWith("http")) return;
    const prev = u.searchParams.get("model");
    u.searchParams.set("model", id);
    // 權重版本：資料夾寫 dir=，GGUF 檔寫 file=
    const gguf = dir.endsWith(".gguf");
    u.searchParams.delete("dir"); u.searchParams.delete("file");
    if (dir) u.searchParams.set(gguf ? "file" : "dir", dir);
    if (app.configSrc === "hf" && PRESETS[id] && !dir) u.searchParams.set("src", "hf"); else u.searchParams.delete("src");
    if (prev && prev !== id && !fromHistory) {
      // 精度是上一個模型的設定，換模型時不帶過去；context、batch、分頁照留
      u.searchParams.delete("prec");
      history.pushState(null, "", href(u));
    } else history.replaceState(null, "", href(u));
  } catch (_) {}
}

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
export function openFromUrl(fallback) {
  let q;
  try { q = new URL(location.href).searchParams; } catch (_) { q = new URLSearchParams(); }
  const id = q.get("model"), dir = q.get("dir") ?? q.get("file");
  const int = k => { const n = parseInt(q.get(k), 10); return Number.isFinite(n) && n > 0 ? n : null; };
  fromHistory = true;
  try {
    // 內建模型預設用內建資料（不連網）；指定了資料夾或 src=hf 才讀 Hugging Face
    if (id && PRESETS[id] && !dir && q.get("src") !== "hf") loadPreset(id);
    else if (id) loadModel(id, dir);
    else if (fallback) loadPreset(fallback);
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
