<!--
  模型摘要。為了不要一次攤開太多資訊，分成兩層：
   1. 永遠看得到：名稱、核對標章、規模（參數 / 啟用 / 權重大小）和主要維度
   2. 細節分頁（一次只看一個）：每層結構、MoE、量化、參數與記憶體、架構細節；選了哪個會記住
-->
<script>
  import { app, switchToHf, loadPreset } from "../lib/app.svelte.js";
  import { radios } from "../lib/radios.js";
  import { INFO, VARIANTS } from "../lib/presets.js";
  import { quantSuffix } from "../lib/modelData.js";
  import { configDtype } from "../lib/tensors.js";
  import { paramsOf } from "../lib/model.js";
  import { prod, fmtP, fmtBytes } from "../lib/format.js";
  import { paramBreakdown, detailSections, dimsOf } from "../lib/summary.js";
  import { kvInfo } from "../lib/keypoints.js";
  import { memEstimate } from "../lib/kvcache.js";
  import { splitQuantizable, SCHEMES, DTYPE_BITS } from "../lib/quant.js";
  import ParamBar from "./ParamBar.svelte";
  import MemCalc from "./MemCalc.svelte";
  import SpecSections from "./SpecSections.svelte";
  import LayerStrip from "./LayerStrip.svelte";
  import MoePanel from "./MoePanel.svelte";
  import { moeStats, isExtraTensor } from "../lib/summary.js";
  import { expectedTensors } from "../lib/graph/ir.js";
  import { TERM_BY_ID, applies } from "../lib/glossary.js";
  import Term from "./Term.svelte";

  // 維度標籤連到術語卡（術語不適用這個模型時不連，避免點進去講的是別的東西）
  const DIM_TERM = { Attention: s => s.mla ? "mla" : s.nkv && s.nkv !== s.nh ? "gqa" : "attention", MoE: "moe", FFN: "glu", DeltaNet: "gdn", Vision: "vit", vocab: "embedding" };
  function dimTerm(k, s) {
    const f = DIM_TERM[k], id = typeof f === "function" ? f(s) : f, t = id && TERM_BY_ID.get(id);
    return t && (id === "attention" || id === "embedding" || applies(t, s)) ? id : null;
  }
  import { layerRows } from "../lib/layers.js";
  import SourceBar from "./SourceBar.svelte";
  import { compareTensors, namePatterns, badPatterns } from "../lib/verify.js";

  // 精度選項：官方 repo（原始模型、量化版）換模型；估算的格式只改 app.precision（在量化版上會先換回原始模型）
  function pickPrec(o) {
    if (o.repo) { if (o.repo === app.id) app.precision = null; else loadPreset(o.repo); return; }
    const root = INFO[app.id]?.base;
    if (root) loadPreset(root);
    app.precision = o.est;
  }
  const s = $derived(app.spec);
  const q = $derived(app.quant);
  const d = $derived.by(() => {
    if (!s) return null;
    const exp = paramsOf(app.graph);
    const isExtra = t => isExtraTensor(t.name, s);
    const list = app.tensors;                       // 邏輯權重（量化的已還原 shape）
    const real = app.header ? list : null;
    const realAll = real ? real.reduce((a, t) => a + prod(t.shape), 0) : null;
    const realP = real ? real.filter(t => !isExtra(t)).reduce((a, t) => a + prod(t.shape), 0) : null;
    const bd = paramBreakdown(list.filter(t => !isExtra(t)));
    const total = bd.total || exp;
    const ms = s.moe ? moeStats(s, list) : null, active = ms ? ms.active : null;
    const size = app.header ? app.header.bytes : list.reduce((a, t) => a + (t.bytes || 0), 0);
    const dt = q ? q.short : app.inferredDtype;
    // 精度：原本的精度 + 其他格式（和原本一樣的格式不重複列）；選了其他格式時權重大小用估算的
    const sp = splitQuantizable(list.filter(t => !isExtra(t)), q);
    const nativeDt = dt || "BF16";
    // 和原本精度一樣的那一個選項（最接近的格式）不重複列
    const nearest = q ? SCHEMES.reduce((a, m) => Math.abs(m.bpw - q.bpw) < Math.abs(a.bpw - q.bpw) ? m : a) : null;
    const same = m => q ? m === nearest && Math.abs(m.bpw - q.bpw) < 0.3 : m.id === "bf16" && /^(BF16|F16)$/.test(nativeDt);
    // 有官方量化版時：原始模型和各個量化版都是一個選項（各自是不同的 Hugging Face repo，選了就換成那個 repo）；
    // 估算的格式接在後面，已經有官方版的格式（例如有 -FP8 repo 就不估 FP8）不列。在量化版上選估算，會先換回原始模型
    const root = INFO[app.id]?.base ?? (VARIANTS[app.id] ? app.id : null);
    const COVERS = { FP8: "fp8", "GPTQ-Int8": "int8", AWQ: "int4", "GPTQ-Int4": "int4" };
    let precOpts, est;
    if (root) {
      const rootDt = configDtype(INFO[root].config) || "BF16";
      const covered = new Set(VARIANTS[root].map(v => COVERS[quantSuffix(v)]));
      est = SCHEMES.filter(m => !covered.has(m.id) && !(m.id === "bf16" && /^(BF16|F16)$/.test(rootDt)));
      precOpts = [{ key: root, repo: root, l: rootDt, orig: true, title: `原始模型 ${root}` },
        ...VARIANTS[root].map(v => ({ key: v, repo: v, l: quantSuffix(v), title: `官方量化版 ${v}（另一個 Hugging Face repo，數字讀自它的 config）` }))];
    } else {
      est = SCHEMES.filter(m => !same(m));
      precOpts = [{ key: app.id, repo: app.id, l: nativeDt, orig: true, title: `模型原本的精度（${q ? q.label : nativeDt}）` }];
    }
    const onRoot = !root || app.id === root;
    const pc = onRoot ? est.find(m => m.id === app.precision) || null : null;
    precOpts.push(...est.map(m => ({ key: "est:" + m.id, est: m.id, l: m.id.toUpperCase(), title: `${m.label}：估算的權重大小` })));
    const precOn = pc ? "est:" + pc.id : app.id;
    const wBytes = pc ? sp.q * pc.bpw / 8 + sp.rest * 2 : size;
    const wLabel = pc ? `${pc.id.toUpperCase()}，估算` : app.header ? `${nativeDt}，實際檔案` : `${nativeDt}，推算`;
    // 記憶體計算機「怎麼算的」裡的權重算式
    const wHow = pc ? `可量化的 Linear 權重 ${fmtP(sp.q)} 個 × ${pc.bpw} bits ÷ 8 ＋ 其他（embedding、norm…）${fmtP(sp.rest)} 個 × 2 bytes`
      : app.header ? `${app.configSrc === "local" ? "本機" : "Hugging Face 上"} ${app.header.gguf ? "GGUF" : "safetensors"} 檔案裡所有 tensor 的實際大小加總${app.header.shards > 1 ? `（${app.header.shards} 個檔案）` : ""}`
      : `每個 tensor 的元素數 × 每個數的 bytes（${nativeDt}）加總，由 config 推算`;
    const scale = [
      ["參數", `${realP != null ? "" : "約 "}${fmtP(realP ?? total)}`, realP != null ? "實際權重檔的參數量（不含 MTP 等額外模組）" : "由 config 和架構模板推算（不含 MTP 等額外模組）", realP != null ? "實際" : "推算"],
      active != null && ["每 token 啟用", fmtP(active), "MoE 每個 token 實際用到的參數（只算選中的 expert）", realP != null ? "依實際權重推算" : "推算"],
      pc ? ["權重大小", fmtBytes(wBytes), `換成 ${pc.label} 的估算（只量化 Linear 權重）`, `${pc.id.toUpperCase()}，估算`]
        : ["權重大小", fmtBytes(size), app.header ? "實際檔案大小" : dt ? `以 ${dt} 推算` : "以 BF16 估算", app.header ? "實際檔案" : dt ? `${dt}，推算` : "BF16 估算"]].filter(Boolean);
    // 執行約需：和記憶體計算機同一份算式、同一組設定（context、batch、KV 精度）
    const kv = kvInfo(s);
    const mem = memEstimate(pc ? wBytes : size, kv, s.maxPos, app.mem);
    const ctxL = mem.ctx >= 1024 ? `${Math.round(mem.ctx / 1024)}K` : mem.ctx;
    scale.push(["執行約需", fmtBytes(mem.total), "權重 + KV cache + 額外開銷的粗估；點開可以調整 context 長度和 batch",
      kv?.cache?.length ? `${ctxL} context${app.mem.batch > 1 ? ` · batch ${app.mem.batch}` : ""}` : "權重 + 額外開銷", "mem"]);
    // 核對：這張圖是用 config + 架構模板「推算」的，拿實際權重檔 / 實際 trace 的參數量來確認沒畫錯
    const checks = [];
    // GGUF 主檔不含視覺編碼器（放在另外的 mmproj 檔），和實際檔案比對時模板的視覺權重不算
    const gguf = !!app.header?.gguf;
    const ggVis = t => gguf && isExtraTensor(t.name, s, { vision: true }) && !isExtra(t);
    const expAll = real ? expectedTensors(app.graph) : null, expT = expAll?.filter(t => !ggVis(t));
    const expReal = exp - (expAll ? expAll.filter(ggVis).reduce((a, t) => a + prod(t.shape), 0) : 0);
    if (realP != null) checks.push({ src: app.configSrc === "local" ? "本機的 GGUF 檔" : "Hugging Face 上的實際權重檔", n: realP, extra: realAll - realP, exp: expReal,
      note: gguf && expReal !== exp ? `GGUF 主檔不含視覺編碼器（在 mmproj 檔），模板的 ${fmtP(exp - expReal)} 視覺權重沒列入比對` : null });
    if (app.trace.g) checks.push({ src: "用 PyTorch 實際建立的模型（Trace 分頁）", n: app.trace.g.num_params, exp });
    for (const c of checks) c.diff = Math.abs(c.n - c.exp) / c.n;
    // 有實際權重檔時，再逐一比對每個權重的名稱和 shape（參數量一樣，結構也可能不同，例如 q/k/v 合併成一個 qkv_proj）
    let names = null;
    // GGUF 的名稱已經換成 Transformers 的命名（gguf.js 的 ggufLogical）
    if (real) {
      const r = compareTensors(expT, real, n => isExtra({ name: n }) || (gguf && n === "rope_freqs.weight"));
      names = { ...r, missP: namePatterns(r.miss), extraP: namePatterns(r.extra), badP: badPatterns(r.bad) };
    }
    const pOk = checks.length > 0 && checks.every(c => c.diff < 0.005);
    const state = !checks.length ? "none" : !pOk || names?.bad.length ? "bad" : names && (names.miss.length || names.extra.length) ? "part" : "ok";
    const verify = { exp, checks, names, state, ok: state === "ok" };
    // 每個精度選項換算後的總記憶體（記憶體計算機在單張 80 GB 放不下時，提示換哪個精度放得下）
    const alts = precOpts.map(o => {
      const m = SCHEMES.find(x => x.id === o.id);
      const bpw = m ? m.bpw : q ? q.bpw : DTYPE_BITS[nativeDt] ?? 16;
      return { id: o.id, l: o.l, bpw, total: memEstimate(m ? sp.q * m.bpw / 8 + sp.rest * 2 : size, kv, s.maxPos, app.mem).total };
    });
    const curBpw = alts.find(a => a.id === (pc?.id ?? null))?.bpw ?? 16;
    return { dims: dimsOf(s), scale, bd, total, verify, sections: detailSections(s), sp, kv, precOpts, precOn, root, pc, wBytes, wLabel, wHow, alts, curBpw };
  });
  let vOpen = $state(false), dimsAll = $state(false);
  // 手機：混合架構也不自動打開「每層結構」，第一屏留給數字，計算圖不被推到一屏以外
  // 細節分頁：沒有 MoE / 量化的模型不顯示那一頁；選過的分頁只在這次瀏覽期間記住（sessionStorage）
  const PANES = [["layers", "每層結構"], ["moe", "MoE"], ["quant", "量化"], ["mem", "參數與記憶體"], ["specs", "架構細節"]];
  // 每層都一樣（例如 24 層全是 Attention）時，層條沒有資訊，不顯示「每層結構」
  const mixed = $derived.by(() => { try { return layerRows(s).some(r => Object.keys(r.legend).length > 1 || Object.keys(r.marks || {}).length); } catch (_) { return true; } });
  const panes = $derived(PANES.filter(([k]) => k === "moe" ? !!s?.moe : k === "quant" ? !!q : k === "layers" ? mixed : true));
  // 細節預設收起（混合架構預設打開「每層結構」）；點目前打開的那一個會收起。
  // 選擇只屬於目前這個模型：換模型就回到預設，計算圖才會留在第一屏。重新整理同一個模型時還原（sessionStorage）
  const saved = (() => { try { localStorage.removeItem("summary_pane"); return JSON.parse(sessionStorage.getItem("summary_pane")); } catch (_) { return null; } })();
  let pick = $state(saved && typeof saved === "object" ? saved : null);
  const mine = $derived(pick && pick.id === app.id ? pick.pane : null);
  const pane = $derived(mine === null ? "" : panes.some(([k]) => k === mine) ? mine : "");
  function choose(k) { pick = { id: app.id, pane: pane === k ? "" : k }; try { sessionStorage.setItem("summary_pane", JSON.stringify(pick)); } catch (_) {} }
</script>

<section class="summary" aria-label="模型摘要">
  <div class="top"><span class="name">{app.id}</span>{#if s}<span class="arch">{s.arch}</span>{/if}{#if q}<span class="qtag" title={q.label}>{q.short}</span>{/if}
    {#if d}
      {@const v = d.verify}
      <button type="button" class="vb {v.state}" aria-expanded={vOpen || v.state === "bad"} onclick={() => (vOpen = !vOpen)}>
        <i class="dot" aria-hidden="true"></i>{v.state === "ok" ? "和實際模型一致" : v.state === "part" ? "參數量一致，部分權重名稱不同" : v.state === "bad" ? "和實際模型不一致" : "未核對"}
      </button>
      <!-- 核對只有這一個入口：內建資料 → 讀 Hugging Face 比對；連不到就在這裡說，旁邊重試。讀過之後可以改回內建資料（不連網） -->
      {#if v.state === "none" && app.configSrc === "preset" && INFO[app.id]}
        {#if app.hfCheck === "fail"}
          <span class="vfail" role="status" title="網路沒有連上，或瀏覽器擋住了對 huggingface.co 的連線">連不到 huggingface.co</span>
          <button type="button" class="vgo" onclick={() => switchToHf(app.id)}>重試</button>
        {:else}
          <button type="button" class="vgo" disabled={app.hfCheck === "checking"} title="連到 huggingface.co 讀實際權重檔的 tensor 名稱和形狀，和推算的結果比對（不會下載權重）" onclick={() => switchToHf(app.id)}>{app.hfCheck === "checking" ? "連線中…" : "用 Hugging Face 核對"}</button>
        {/if}
      {:else if app.configSrc === "hf" && INFO[app.id] && !app.loading}
        <button type="button" class="vgo" title="改用網站預先存好的 config 和 trace，不用連網" onclick={() => loadPreset(app.id)}>改回內建資料</button>
      {/if}
    {/if}
    <span class="srcw"><SourceBar /></span>
  </div>
  {#if d && (vOpen || d.verify.state === "bad")}
    {@const v = d.verify}
    <div class="vexp">
      <p>這頁的計算圖和數字是用 <code>config.json</code> 加上架構模板<b>推算</b>出來的。為了確定沒畫錯，會拿實際模型的參數量來比對：</p>
      {#if v.checks.length}
        <ul>
          {#each v.checks as c}
            <li class:bad={c.diff >= 0.005}>{c.src}：{fmtP(c.n)}{c.diff < 0.005 ? "，一致" : `，推算是 ${fmtP(c.exp)}，相差 ${(c.diff * 100).toFixed(1)}%`}{c.extra ? `（另有 ${fmtP(c.extra)} ${s.vis ? "MTP" : "視覺編碼器 / MTP"} 權重沒列入比對）` : ""}{c.note ? `（${c.note}）` : ""}</li>
          {/each}
          {#if v.names}
            {@const nm = v.names}
            <li class:bad={nm.bad.length} class:part={!nm.bad.length && (nm.miss.length || nm.extra.length)}>權重名稱和 shape：模板的 {nm.n} 個權重中 {nm.match} 個和實際檔案完全一致。
              {#if nm.bad.length}<div class="nl">shape 不同 {nm.bad.length} 個：{#each nm.badP.shown as b, i}{i ? "、" : ""}<code>{b.name}</code>（{b.n > 1 ? `× ${b.n}，` : ""}推算 {b.exp}，實際 {b.real}）{/each}{nm.badP.more ? ` 等 ${nm.badP.more + nm.badP.shown.length} 種` : ""}</div>{/if}
              {#if nm.miss.length}<div class="nl">圖上有、檔案沒有 {nm.miss.length} 個：{#each nm.missP.shown as x, i}{i ? "、" : ""}<code>{x}</code>{/each}{nm.missP.more ? ` 等 ${nm.missP.more + nm.missP.shown.length} 種` : ""}</div>{/if}
              {#if nm.extra.length}<div class="nl">檔案有、圖上沒有 {nm.extra.length} 個：{#each nm.extraP.shown as x, i}{i ? "、" : ""}<code>{x}</code>{/each}{nm.extraP.more ? ` 等 ${nm.extraP.more + nm.extraP.shown.length} 種` : ""}</div>{/if}
            </li>
          {/if}
        </ul>
        {#if v.state === "part"}<p class="m">參數量對得上，但有些權重的名稱不同：可能只是命名習慣不同，也可能是實際的結構和圖上畫的不一樣（例如 q、k、v 三個 Linear 合併成一個 <code>qkv_proj</code>）。以「權重」分頁的實際權重為準。</p>
        {:else}<p class="m">{v.ok ? "一致代表層數、維度、每個權重的大小都對得上，可以放心看圖。" : `不一致代表模板可能漏掉或多算了某些結構，請以「權重」${app.trace?.status === "ok" ? "或「Trace」" : ""}分頁為準。`}</p>{/if}
      {:else}
        <p class="m">{app.configSrc === "preset" && INFO[app.id] ? "內建資料沒有實際權重檔，這個模型也沒有 trace，所以數字都是推算的。按「用 Hugging Face 核對」會讀實際權重檔的 tensor 清單來比對（不會下載權重）。" : "這個模型沒有實際權重檔或 trace 可以比對，所以數字都是推算的，可能有誤差。"}</p>
      {/if}
    </div>
  {/if}
  {#if d}
    <div class="prec">
      <span class="gl">精度</span>
      <!-- 一個 radiogroup，畫成兩段：實際的 repo（原始、官方量化版）和估算的格式；窄螢幕各佔一行 -->
      <div class="pgrp" role="radiogroup" aria-label="精度" {@attach radios}>
        {#each [d.precOpts.filter(o => o.repo), d.precOpts.filter(o => o.est)] as part, pi}
          {#if part.length}
            <div class="pseg">
              {#if pi}<span class="sep" aria-hidden="true">估算</span>{/if}
              {#each part as o (o.key)}
                <button type="button" role="radio" aria-checked={d.precOn === o.key} title={o.title} onclick={() => pickPrec(o)}>{o.l}{#if o.orig}<span class="orig">原始</span>{/if}</button>
              {/each}
            </div>
          {/if}
        {/each}
      </div>
    </div>
    <div class="stats">
      <div class="grp">
        <span class="gl">規模</span>
        <div class="row">
          {#each d.scale as [k, v, tip, sub, to]}
            {#if to}
              <button type="button" class="st big go" title={tip} aria-controls="sum-pane" aria-expanded={pane === to} onclick={() => choose(to)}><span class="k">{k}</span><span class="v">{v}</span><span class="sub">{sub}</span></button>
            {:else}
              <div class="st big" title={tip}><span class="k">{k}</span><span class="v">{v}</span>{#if sub}<span class="sub">{sub}</span>{/if}</div>
            {/if}
          {/each}
        </div>
      </div>
      <div class="grp">
        <span class="gl">維度</span>
        <div class="row dims" class:all={dimsAll}>{#each d.dims as [k, v, tip]}{@const tid = dimTerm(k, s)}<div class="st"><span class="k">{#if tid}<Term id={tid}>{k}</Term>{:else}{k}{/if}</span><span class="v" title={tip}>{v}</span></div>{/each}
          {#if d.dims.length > 4}<button type="button" class="dmore" aria-expanded={dimsAll} onclick={() => (dimsAll = !dimsAll)}>{dimsAll ? "收起" : `其他 ${d.dims.length - 4} 項`}</button>{/if}</div>
      </div>
    </div>

    <div class="detail">
      <div class="tabs" class:open={pane} role="group" aria-label="模型細節">
        {#each panes as [k, l]}
          <button type="button" aria-controls="sum-pane" aria-expanded={pane === k} onclick={() => choose(k)}><svg viewBox="0 0 16 16" aria-hidden="true"><path d="M6 4l4 4-4 4" /></svg>{l}</button>
        {/each}
      </div>
      {#if pane}
      <div class="pane" id="sum-pane">
        {#if pane === "layers"}
          <LayerStrip />
        {:else if pane === "moe"}
          <MoePanel />
        {:else if pane === "quant" && q}
          <div class="quant">
            <span class="qh">{q.label}</span>
            <span class="qn">Linear 權重以約 {q.bpw.toFixed(2)} bits / 權重存放（含 scale / zero point）；embedding、norm、router{q.skip.length ? " 和下面列出的模組" : " 等"}維持原本精度。計算圖上標 <b>{q.short}</b> 的是被量化的 Linear。</span>
          </div>
          <SpecSections sections={[["量化設定", q.rows]]} />
          {#if q.skipGroups?.length}
            <section class="skip">
              <h3>不量化的模組 <span class="cnt">{q.skip.length}</span></h3>
              <ul class="mono">{#each q.skipGroups as g}<li><span>{g.name}</span>{#if g.n > 1}<span class="n">× {g.n}</span>{/if}</li>{/each}</ul>
            </section>
          {/if}
        {:else if pane === "mem"}
          <div class="inner">
            <h4>參數分布</h4>
            <ParamBar by={d.bd.by} total={d.total} />
            <h4>需要多少記憶體</h4>
            <MemCalc w={d.wBytes} wLabel={d.wLabel} wHow={d.wHow} kv={d.kv} maxPos={s.maxPos} moe={!!s.moe} alts={d.alts} curBpw={d.curBpw} />
          </div>
        {:else}
          <SpecSections sections={d.sections} />
        {/if}
      </div>
      {/if}
    </div>
  {:else if !app.loading}
    <p class="note">沒有 config 可以顯示。</p>
  {/if}
</section>

<style>
  .summary{background:var(--panel);border:1px solid var(--line);border-radius:var(--r-lg);padding:16px 20px;display:flex;flex-direction:column;gap:16px}
  .top{display:flex;flex-wrap:wrap;gap:4px 16px;align-items:center}
  .name{font-family:var(--font-mono);font-size:var(--fs-title);font-weight:500;overflow-wrap:anywhere}
  .arch{color:var(--muted);font-size:var(--fs-label)}
  .qtag{font-size:var(--fs-meta);font-family:var(--font-mono);color:var(--fg);border:1px solid var(--line);border-radius:var(--r-sm);padding:0 6px}
  .srcw{margin-left:auto;min-width:0}
  @media (max-width:700px){ .srcw{margin-left:0;flex-basis:100%} }
  /* 手機：模型類別名稱很長、自己佔一行，「架構細節」裡也有，這裡省掉，讓核對狀態和按鈕接在名稱下面同一行 */
  @media (max-width:560px){ .arch{display:none} .name{flex-basis:100%} }
  .prec{display:flex;flex-wrap:wrap;align-items:center;gap:8px 12px}
  .pseg{display:inline-flex;border:1px solid var(--line);border-radius:var(--r);overflow:hidden;background:var(--panel);max-width:100%;overflow-x:auto}
  .pseg button{all:unset;cursor:pointer;padding:4px clamp(8px,2vw,12px);font-size:var(--fs-label);color:var(--muted);white-space:nowrap;font-variant-numeric:tabular-nums;transition:background-color .12s,color .12s}
  @media (pointer:coarse){ .pseg button{display:inline-flex;align-items:center;min-height:38px} }
  .pseg button + button{border-left:1px solid var(--line)}
  .pseg button:hover{color:var(--fg);background:var(--bg)}
  .pseg button[aria-checked=true]{background:var(--accent);color:var(--accent-fg)}
  .pseg button:focus-visible{outline:2px solid var(--accent);outline-offset:-2px}
  .pseg button[aria-checked=true]:focus-visible{outline-color:var(--accent-fg);outline-offset:-4px}
  .pgrp{display:flex;flex-wrap:wrap;gap:6px;min-width:0}
  .pseg .sep{display:inline-flex;align-items:center;padding:0 8px;font-size:var(--fs-meta);color:var(--muted);background:var(--bg);border-right:1px solid var(--line);white-space:nowrap}
  .pseg .sep + button{border-left:0}
  .orig{font-size:var(--fs-meta);margin-left:4px;opacity:.7}
  /* 規模和維度：維度放得進同一列（不換行）時並排，放不下就整組換到下一列佔滿寬度，不會在左下角留一塊空白。
     兩組之間的直線是每組自己的左邊框；換到下一列開頭的那組，邊框落在左邊 33px 外，被 clip-path 切掉 */
  .stats{display:flex;flex-wrap:wrap;row-gap:16px;margin-left:-33px;clip-path:inset(-100vh -100vw -100vh 33px)}
  .grp{display:flex;flex-direction:column;gap:6px;min-width:0}
  .stats>.grp{flex:0 0 auto;max-width:100%;padding-left:32px;margin-right:32px;border-left:1px solid var(--line)}
  .stats>.grp:last-child{flex:1 0 auto;margin-right:0}
  .gl{font-size:var(--fs-label);color:var(--muted)}
  .row{display:flex;flex-wrap:wrap;gap:8px 24px}
  .st{display:flex;flex-direction:column;gap:2px;min-width:0}
  .k{color:var(--muted);font-size:var(--fs-label)}
  .v{font-family:var(--font-mono);font-size:var(--fs-body);font-weight:500;font-variant-numeric:tabular-nums}
  .st.big .v{font-size:var(--fs-stat);line-height:1.2}
  .go{all:unset;cursor:pointer;display:flex;flex-direction:column;gap:2px;min-width:0;border-radius:var(--r-sm)}
  .go .v{text-decoration:underline;text-decoration-color:var(--line);text-decoration-thickness:1px;text-underline-offset:5px;transition:text-decoration-color .12s}
  .go:hover .v,.go[aria-expanded=true] .v{text-decoration-color:currentColor}
  .go:focus-visible{outline:2px solid var(--accent);outline-offset:4px}
  .sub{font-size:var(--fs-meta);color:var(--muted)}
  @media (max-width:700px){ .stats{flex-direction:column;margin-left:0;clip-path:none;row-gap:12px} .stats>.grp{padding-left:0;margin-right:0;border-left:0} .grp+.grp{padding-left:0;border-left:0;padding-top:12px;border-top:1px solid var(--line);width:100%} }
  /* 手機：卡片收緊，規模的三個數字排成一列，讓計算圖早一點出現 */
  /* 維度：手機只列前 4 項，其他收在「其他 N 項」後面；桌面全部列出，按鈕不顯示 */
  .dmore{display:none}
  @media (max-width:560px){
    .dims:not(.all) > .st:nth-of-type(n+5){display:none}
    .dmore{all:unset;display:inline-flex;align-items:flex-end;cursor:pointer;font-size:var(--fs-label);color:var(--fg);text-decoration:underline;text-decoration-color:var(--line);text-underline-offset:3px;min-height:40px}
    .dmore:focus-visible{outline:2px solid var(--accent);outline-offset:2px;border-radius:var(--r-sm)}
    .summary{padding:12px 16px;gap:12px}
    .summary .detail{margin-inline:-16px;padding-inline:16px;margin-bottom:-12px}
    .stats{gap:8px}
    .grp:first-child .row{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px 12px;width:100%}
    .grp:first-child{width:100%}
    /* MoE 模型有四個數字：排成 2 × 2，不要剩一個落單 */
    .grp:first-child .row:has(> :nth-child(4)){grid-template-columns:repeat(2,minmax(0,1fr))}
    .st.big .v{font-size:var(--fs-title)}
    .grp+.grp{padding-top:8px}
    /* 細節分頁排成一列，放不下時左右滑 */
    .detail .tabs{flex-wrap:nowrap;gap:20px;overflow-x:auto;scrollbar-width:none;margin-inline:-16px;padding-inline:16px}
    .detail .tabs::-webkit-scrollbar{display:none}
    .detail .tabs button{flex:none}
  }
  .detail{border-top:1px solid var(--line);margin-inline:-20px;padding-inline:20px}
  .detail{margin-bottom:-16px}
  .tabs{display:flex;flex-wrap:wrap;gap:24px}
  .tabs.open{border-bottom:1px solid var(--line)}
  /* 細節列是一排展開開關（不是分頁）：chevron 在前、打開時轉向下並變墨色，不畫分頁的底線，和下面計算圖／權重／Trace 的分頁區分 */
  .tabs button{all:unset;cursor:pointer;padding:10px 0;font-size:var(--fs-label);color:var(--muted);display:inline-flex;align-items:center;gap:4px;transition:color .12s}
  .tabs button:hover{color:var(--fg)}
  .tabs svg{width:12px;height:12px;fill:none;stroke:currentColor;stroke-width:1.5;transition:transform .15s}
  .tabs button[aria-expanded=true]{color:var(--fg);font-weight:500}
  .tabs button[aria-expanded=true] svg{transform:rotate(90deg)}
  .tabs button:focus-visible{outline:2px solid var(--accent);outline-offset:2px;border-radius:var(--r-sm)}
  .pane{padding:16px 0 20px;display:flex;flex-direction:column;gap:12px;min-width:0}
  .quant{display:flex;flex-direction:column;gap:4px;font-size:var(--fs-ui);line-height:1.6;max-width:72ch}
  .qh{font-weight:500}
  .qn{color:var(--muted)}
  /* 不量化的模組：層號合併成 N 的模式清單，次數靠右對齊 */
  .skip{margin-top:4px}
  .skip h3{margin:0 0 6px;font-size:var(--fs-body);font-weight:500;padding-bottom:4px;border-bottom:1px solid var(--line);display:flex;align-items:baseline;gap:8px}
  .skip .cnt{font-family:var(--font-mono);font-size:var(--fs-label);color:var(--muted);font-variant-numeric:tabular-nums}
  .skip ul{list-style:none;margin:0;padding:0;columns:440px;column-gap:32px;font-size:var(--fs-label);line-height:1.7}
  .skip li{display:flex;gap:12px;break-inside:avoid;min-width:0}
  .skip li>span:first-child{overflow-wrap:anywhere;min-width:0}
  .skip .n{flex:none;color:var(--muted);font-variant-numeric:tabular-nums}
  .inner{display:flex;flex-direction:column;gap:12px}
  h4{margin:0;font-size:var(--fs-ui);color:var(--fg);font-weight:500}
  h4 ~ h4{margin-top:12px}
  .vb{all:unset;cursor:pointer;font-size:var(--fs-label);display:inline-flex;align-items:center;gap:6px;color:var(--muted);border-bottom:1px dotted var(--line);line-height:1.5}
  .vb:hover{color:var(--fg)}
  @media (pointer:coarse){ .vb{min-height:40px;border-bottom:0;text-decoration:underline dotted var(--line);text-underline-offset:4px} }
  .vb:focus-visible{outline:2px solid var(--accent);outline-offset:2px;border-radius:var(--r-sm)}
  .dot{width:6px;height:6px;border-radius:50%;background:var(--edge);flex:none}
  .vb.ok .dot{background:var(--ok)} .vb.bad .dot{background:var(--warn)} .vb.part .dot{background:var(--mlp)}
  .vb.bad{color:var(--warn)}
  .vfail{font-size:var(--fs-label);color:var(--warn);line-height:1.5}
  .vgo{all:unset;cursor:pointer;font-size:var(--fs-label);color:var(--fg);text-decoration:underline;text-decoration-color:var(--line);text-underline-offset:3px;line-height:1.5}
  .vgo:hover:not(:disabled){text-decoration-color:currentColor}
  .vgo:disabled{color:var(--muted);cursor:progress}
  .vgo:focus-visible{outline:2px solid var(--accent);outline-offset:2px;border-radius:var(--r-sm)}
  @media (pointer:coarse){ .vgo{min-height:40px;display:inline-flex;align-items:center} }
  .nl{margin-top:2px;overflow-wrap:anywhere}
  .vexp li.part{color:var(--fg)}
  .vexp{font-size:var(--fs-label);background:var(--bg);border:1px solid var(--line);border-radius:var(--r);padding:8px 12px;display:flex;flex-direction:column;gap:4px}
  .vexp p{margin:0;line-height:1.55}
  .vexp ul{margin:0;padding-left:18px}
  .vexp li.bad{color:var(--warn)}
  .vexp .m{color:var(--muted)}
  .vexp code{font-family:var(--font-mono);font-size:var(--fs-label)}
</style>
