<!--
  模型摘要。為了不要一次攤開太多資訊，分成兩層：
   1. 永遠看得到：名稱、核對標章、規模（參數 / 啟用 / 權重大小）和主要維度
   2. 細節分頁（一次只看一個）：每層結構、MoE、量化、參數與記憶體、架構細節；選了哪個會記住
-->
<script>
  import { app } from "../lib/app.svelte.js";
  import { paramsOf } from "../lib/model.js";
  import { prod, fmtP, fmtBytes } from "../lib/format.js";
  import { paramBreakdown, detailSections, dimsOf } from "../lib/summary.js";
  import { kvInfo } from "../lib/keypoints.js";
  import { splitQuantizable, SCHEMES } from "../lib/quant.js";
  import ParamBar from "./ParamBar.svelte";
  import MemCalc from "./MemCalc.svelte";
  import SpecSections from "./SpecSections.svelte";
  import LayerStrip from "./LayerStrip.svelte";
  import MoePanel from "./MoePanel.svelte";
  import { moeStats } from "../lib/summary.js";
  import { expectedTensors } from "../lib/graph/ir.js";
  import { compareTensors, namePatterns, badPatterns } from "../lib/verify.js";

  const s = $derived(app.spec);
  const q = $derived(app.quant);
  const d = $derived.by(() => {
    if (!s) return null;
    const exp = paramsOf(app.graph);
    const isExtra = t => /^mtp\.|(^|\.)mtp\./.test(t.name) || (!s.vis && /(^|\.)(visual|vision_tower|vision_model)\.|multi_modal_projector/.test(t.name));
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
    const precOpts = [{ id: null, l: nativeDt, title: `模型原本的精度（${q ? q.label : nativeDt}）` },
      ...SCHEMES.filter(m => !same(m)).map(m => ({ id: m.id, l: m.id.toUpperCase(), title: m.label }))];
    const pc = SCHEMES.find(m => m.id === app.precision && !same(m)) || null;
    const wBytes = pc ? sp.q * pc.bpw / 8 + sp.rest * 2 : size;
    const wLabel = pc ? `${pc.id.toUpperCase()}，估算` : app.header ? `${nativeDt}，實際檔案` : `${nativeDt}，推定`;
    // 記憶體計算機「怎麼算的」裡的權重算式
    const wHow = pc ? `可量化的 Linear 權重 ${fmtP(sp.q)} 個 × ${pc.bpw} bits ÷ 8 ＋ 其他（embedding、norm…）${fmtP(sp.rest)} 個 × 2 bytes`
      : app.header ? `Hugging Face 上 safetensors 檔案裡所有 tensor 的實際大小加總${app.header.shards > 1 ? `（${app.header.shards} 個檔案）` : ""}`
      : `每個 tensor 的元素數 × 每個數的 bytes（${nativeDt}）加總，由 config 推算`;
    const scale = [
      ["參數", `${realP != null ? "" : "約 "}${fmtP(realP ?? exp)}`, realP != null ? "實際權重檔的參數量" : "由 config 和架構模板推算"],
      active != null && ["每 token 啟用", fmtP(active), "MoE 每個 token 實際用到的參數"],
      pc ? ["權重大小", fmtBytes(wBytes), `換成 ${pc.label} 的估算（只量化 Linear 權重）`, `${pc.id.toUpperCase()}，估算`]
        : ["權重大小", fmtBytes(size), app.header ? "實際檔案大小" : dt ? `以 ${dt} 推定` : "以 BF16 估算", app.header ? "" : dt ? `${dt}，推定` : "BF16 估算"]].filter(Boolean);
    // 核對：這張圖是用 config + 架構模板「推算」的，拿實際權重檔 / 實際 trace 的參數量來確認沒畫錯
    const checks = [];
    if (realP != null) checks.push({ src: "Hugging Face 上的實際權重檔", n: realP, extra: realAll - realP });
    if (app.trace.g) checks.push({ src: "用 PyTorch 實際建立的模型（Trace 分頁）", n: app.trace.g.num_params });
    for (const c of checks) c.diff = Math.abs(c.n - exp) / c.n;
    // 有實際權重檔時，再逐一比對每個權重的名稱和 shape（參數量一樣，結構也可能不同，例如 q/k/v 合併成一個 qkv_proj）
    let names = null;
    if (real) {
      const r = compareTensors(expectedTensors(app.graph), real, n => isExtra({ name: n }));
      names = { ...r, missP: namePatterns(r.miss), extraP: namePatterns(r.extra), badP: badPatterns(r.bad) };
    }
    const pOk = checks.length > 0 && checks.every(c => c.diff < 0.005);
    const state = !checks.length ? "none" : !pOk || names?.bad.length ? "bad" : names && (names.miss.length || names.extra.length) ? "part" : "ok";
    const verify = { exp, checks, names, state, ok: state === "ok" };
    // 記憶體估算
    const kv = kvInfo(s);
    return { dims: dimsOf(s), scale, bd, total, verify, sections: detailSections(s), sp, kv, precOpts, pc, wBytes, wLabel, wHow };
  });
  let vOpen = $state(false);
  // 細節分頁：沒有 MoE / 量化的模型不顯示那一頁；選過的分頁記在 localStorage
  const PANES = [["layers", "每層結構"], ["moe", "MoE"], ["quant", "量化"], ["mem", "參數與記憶體"], ["specs", "架構細節"]];
  const panes = $derived(PANES.filter(([k]) => k === "moe" ? !!s?.moe : k === "quant" ? !!q : true));
  let pick = $state((() => { try { return localStorage.getItem("summary_pane") || "layers"; } catch (_) { return "layers"; } })());
  const pane = $derived(panes.some(([k]) => k === pick) ? pick : panes[0]?.[0]);
  function choose(k) { pick = k; try { localStorage.setItem("summary_pane", k); } catch (_) {} }
  function key(e, i) {
    const dd = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0; if (!dd) return;
    const n = panes[(i + dd + panes.length) % panes.length][0]; choose(n);
    e.currentTarget.parentElement.querySelector(`[data-k="${n}"]`)?.focus();
  }
</script>

<section class="summary" aria-label="模型摘要">
  <div class="top"><span class="name">{app.id}</span>{#if s}<span class="arch">{s.arch}</span>{/if}{#if q}<span class="qtag" title={q.label}>{q.short}</span>{/if}
    {#if d}
      {@const v = d.verify}
      <button type="button" class="vb {v.state}" aria-expanded={vOpen || v.state === "bad"} onclick={() => (vOpen = !vOpen)}>
        {v.state === "ok" ? "✓ 已和實際模型核對" : v.state === "part" ? "✓ 參數量一致 · 部分權重名稱不同" : v.state === "bad" ? "⚠ 和實際模型不一致" : "未核對"}
      </button>
    {/if}
  </div>
  {#if d && (vOpen || d.verify.state === "bad")}
    {@const v = d.verify}
    <div class="vexp">
      <p>這頁的計算圖和數字是用 <code>config.json</code> 加上架構模板<b>推算</b>出來的。為了確定沒畫錯，會拿實際模型的參數量來比對：</p>
      {#if v.checks.length}
        <ul>
          {#each v.checks as c}
            <li class:bad={c.diff >= 0.005}>{c.src}：{fmtP(c.n)}{c.diff < 0.005 ? "，一致" : `，推算是 ${fmtP(v.exp)}，相差 ${(c.diff * 100).toFixed(1)}%`}{c.extra ? `（另有 ${fmtP(c.extra)} ${s.vis ? "MTP" : "視覺編碼器 / MTP"} 權重沒列入比對）` : ""}</li>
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
        {#if v.state === "part"}<p class="m">參數量對得上，但有些權重的名稱不同：可能只是命名習慣不同，也可能是實際的結構和圖上畫的不一樣（例如 q、k、v 三個 Linear 合併成一個 <code>qkv_proj</code>）。以「權重 Tensors」分頁的實際權重為準。</p>{/if}
        <p class="m">{v.state === "part" ? "" : v.ok ? "一致代表層數、維度、每個權重的大小都對得上，可以放心看圖。" : "不一致代表模板可能漏掉或多算了某些結構，請以「權重 Tensors」或「實際 Trace」分頁為準。"}</p>
      {:else}
        <p class="m">這個模型沒有實際權重檔或 trace 可以比對，所以數字都是推算的，可能有誤差。</p>
      {/if}
    </div>
  {/if}
  {#if d}
    <div class="prec">
      <span class="gl">精度</span>
      <div class="pseg" role="radiogroup" aria-label="精度">
        {#each d.precOpts as o}
          <button type="button" role="radio" aria-checked={(d.pc?.id ?? null) === o.id} title={o.title} onclick={() => (app.precision = o.id)}>{o.l}{#if o.id === null}<span class="orig">原始</span>{/if}</button>
        {/each}
      </div>
      <span class="ph">{d.pc ? `換成 ${d.pc.label} 時的估算：權重大小和記憶體跟著改` : "選別的精度，看權重大小和記憶體會變多少"}</span>
    </div>
    <div class="stats">
      <div class="grp">
        <span class="gl">規模</span>
        <div class="row">{#each d.scale as [k, v, tip, sub]}<div class="st big" title={tip}><span class="k">{k}</span><span class="v">{v}</span>{#if sub}<span class="sub">{sub}</span>{/if}</div>{/each}</div>
      </div>
      <div class="grp">
        <span class="gl">維度</span>
        <div class="row">{#each d.dims as [k, v, tip]}<div class="st" title={tip}><span class="k">{k}</span><span class="v">{v}</span></div>{/each}</div>
      </div>
    </div>

    <div class="detail">
      <div class="seg" role="tablist" aria-label="模型細節">
        {#each panes as [k, l], i}
          <button type="button" role="tab" data-k={k} id="sum-tab-{k}" aria-controls="sum-pane" aria-selected={pane === k} tabindex={pane === k ? 0 : -1}
            onclick={() => choose(k)} onkeydown={e => key(e, i)}>{l}</button>
        {/each}
      </div>
      <div class="pane" id="sum-pane" role="tabpanel" aria-labelledby="sum-tab-{pane}">
        {#if pane === "layers"}
          <p class="hint">一格一層，顏色是這一層用的 block 類型；點圖例可以在計算圖上找到那種層。</p>
          <LayerStrip />
        {:else if pane === "moe"}
          <MoePanel />
        {:else if pane === "quant" && q}
          <div class="quant">
            <span class="qh">{q.label}</span>
            <span class="qn">Linear 權重以約 {q.bpw.toFixed(2)} bits / 權重存放（含 scale / zero point）；embedding、norm、{q.skip.length ? q.skip.join("、") + "、" : ""}router 等維持原本精度。計算圖上標 <b>{q.short}</b> 的是被量化的 Linear。</span>
          </div>
          <SpecSections sections={[["量化設定", q.rows]]} />
        {:else if pane === "mem"}
          <div class="inner">
            <h4>參數分布</h4>
            <ParamBar by={d.bd.by} total={d.total} />
            <h4>需要多少記憶體</h4>
            <MemCalc w={d.wBytes} wLabel={d.wLabel} wHow={d.wHow} kv={d.kv} maxPos={s.maxPos} moe={!!s.moe} />
          </div>
        {:else}
          <SpecSections sections={d.sections} />
        {/if}
      </div>
    </div>
  {:else if !app.loading}
    <p class="note">沒有 config 可以顯示。</p>
  {/if}
</section>

<style>
  .summary{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px;display:flex;flex-direction:column;gap:10px}
  .top{display:flex;flex-wrap:wrap;gap:6px 16px;align-items:baseline}
  .name{font-family:var(--font-mono);font-size:1rem;font-weight:500;overflow-wrap:anywhere}
  .arch{color:var(--muted);font-size:.85rem}
  .qtag{font-size:.72rem;font-weight:700;color:var(--accent);border:1px solid var(--accent);border-radius:4px;padding:0 5px}
  .prec{display:flex;flex-wrap:wrap;align-items:center;gap:6px 12px}
  .pseg{display:inline-flex;border:1px solid var(--line);border-radius:7px;overflow:hidden;background:var(--bg);max-width:100%;overflow-x:auto}
  .pseg button{all:unset;cursor:pointer;padding:3px clamp(7px,2vw,12px);font-size:.8rem;color:var(--muted);white-space:nowrap;font-variant-numeric:tabular-nums}
  .pseg button + button{border-left:1px solid var(--line)}
  .pseg button:hover{color:var(--fg)}
  .pseg button[aria-checked=true]{background:var(--accent);color:var(--accent-fg);font-weight:600}
  .pseg button:focus-visible{outline:2px solid var(--accent);outline-offset:-2px}
  .orig{font-size:.66rem;margin-left:4px;opacity:.8}
  .ph{font-size:.72rem;color:var(--muted)}
  .stats{display:flex;flex-wrap:wrap;gap:10px 28px;align-items:flex-start}
  .grp{display:flex;flex-direction:column;gap:4px;min-width:0}
  .grp+.grp{padding-left:28px;border-left:1px solid var(--line)}
  .gl{font-size:.68rem;font-weight:600;letter-spacing:.08em;color:var(--muted)}
  .row{display:flex;flex-wrap:wrap;gap:6px 22px}
  .st{display:flex;flex-direction:column;min-width:0}
  .k{color:var(--muted);font-size:.74rem}
  .v{font-family:var(--font-mono);font-size:.98rem;font-weight:600;font-variant-numeric:tabular-nums}
  .st.big .v{font-size:1.15rem}
  .sub{font-size:.68rem;color:var(--muted)}
  @media (max-width:700px){ .grp+.grp{padding-left:0;border-left:0;padding-top:10px;border-top:1px solid var(--line);width:100%} }
  .detail{border:1px solid var(--line);border-radius:8px;overflow:hidden}
  .seg{display:flex;flex-wrap:wrap;gap:2px;padding:4px;background:var(--bg);border-bottom:1px solid var(--line)}
  .seg button{background:none;border:0;border-radius:6px;padding:5px 12px;font-size:.82rem;color:var(--muted);cursor:pointer}
  .seg button:hover{color:var(--fg)}
  .seg button[aria-selected=true]{background:var(--panel);color:var(--fg);font-weight:600;box-shadow:0 0 0 1px var(--line)}
  .seg button:focus-visible{outline:2px solid var(--accent)}
  .pane{padding:12px 14px;display:flex;flex-direction:column;gap:10px;min-width:0}
  .hint{margin:0;font-size:.76rem;color:var(--muted)}
  .quant{display:flex;flex-direction:column;gap:4px;font-size:.84rem;line-height:1.6;max-width:72ch}
  .qh{font-weight:600}
  .qn{color:var(--muted)}
  .inner{display:flex;flex-direction:column;gap:10px}
  h4{margin:0;font-size:.76rem;color:var(--muted);font-weight:600}
  .tables{display:flex;flex-wrap:wrap;gap:12px 40px;align-items:flex-start}
  .mem{border-collapse:collapse;font-size:.82rem;width:fit-content;max-width:100%}
  .mem th,.mem td{padding:3px 16px 3px 0;text-align:left;font-variant-numeric:tabular-nums}
  .mem th{color:var(--muted);font-weight:500;border-bottom:1px solid var(--line)}
  .mem tr.cur td{color:var(--accent);font-weight:600}
  .vb{all:unset;cursor:pointer;font-size:.74rem;border:1px solid currentColor;border-radius:10px;padding:0 8px;line-height:1.6}
  .vb:focus-visible{outline:2px solid var(--accent)}
  .vb.ok{color:var(--ok)} .vb.bad{color:var(--warn)} .vb.none{color:var(--muted)} .vb.part{color:var(--accent)}
  .nl{margin-top:2px;overflow-wrap:anywhere}
  .vexp li.part{color:var(--fg)}
  .vexp{font-size:.8rem;background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:8px 10px;display:flex;flex-direction:column;gap:4px}
  .vexp p{margin:0;line-height:1.55}
  .vexp ul{margin:0;padding-left:18px}
  .vexp li.bad{color:var(--warn)}
  .vexp .m{color:var(--muted)}
  .vexp code{font-family:var(--font-mono);font-size:.76rem}
</style>
