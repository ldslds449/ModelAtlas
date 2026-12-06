<!-- 模型摘要：維度（最重要）、量化、參數量與記憶體（收合）、架構細節、和實際權重 / trace 的比對 -->
<script>
  import { app } from "../lib/app.svelte.js";
  import { paramsOf } from "../lib/model.js";
  import { prod, fmtP, fmtBytes } from "../lib/format.js";
  import { paramBreakdown, detailSections, dimsOf } from "../lib/summary.js";
  import { kvInfo } from "../lib/keypoints.js";
  import { SCHEMES, splitQuantizable } from "../lib/quant.js";
  import ParamBar from "./ParamBar.svelte";
  import SpecSections from "./SpecSections.svelte";
  import LayerStrip from "./LayerStrip.svelte";
  import MoePanel from "./MoePanel.svelte";
  import { moeStats } from "../lib/summary.js";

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
    const meta = [
      `${realP != null ? "" : "約 "}${fmtP(realP ?? exp)} 參數`,
      active != null && `每 token 用 ${fmtP(active)}`,
      `權重 ${fmtBytes(size)}${app.header ? "" : `（${dt ? dt + "，推定" : "以 BF16 估算"}）`}`].filter(Boolean);
    const checks = [];
    if (realP != null) {
      const diff = Math.abs(realP - exp) / realP, extraP = realAll - realP;
      checks.push(diff < 0.005 ? { ok: true, text: `模板的維度和實際權重一致（${fmtP(realP)} 參數）` }
        : { ok: false, text: `模板推算 ${fmtP(exp)}，實際權重 ${fmtP(realP)}，相差 ${(diff * 100).toFixed(1)}%。模板可能漏掉某些結構，請以「權重 Tensors」為準。` });
      if (extraP) checks.push({ note: true, text: `另有 ${fmtP(extraP)} ${s.vis ? "MTP" : "視覺編碼器 / MTP"} 權重未列入比對。` });
    }
    const tg = app.trace.g;
    if (tg) {
      const tp = tg.num_params, dd = Math.abs(tp - exp) / tp;
      checks.push(dd < 0.005 ? { ok: true, text: `實際 trace 的模型也一致（${fmtP(tp)} 參數）` }
        : { ok: false, text: `實際 trace 的模型有 ${fmtP(tp)} 參數，模板推算 ${fmtP(exp)}，相差 ${(dd * 100).toFixed(1)}%，請以 Trace 分頁為準。` });
    }
    // 記憶體估算：不同量化方式的權重大小 + KV cache
    const sp = splitQuantizable(list, q);
    const near = q ? SCHEMES.reduce((a, m) => Math.abs(m.bpw - q.bpw) < Math.abs(a.bpw - q.bpw) ? m : a) : null;
    const mem = SCHEMES.map(m => ({ label: m.label, bytes: sp.q * m.bpw / 8 + sp.rest * 2, cur: near === m && Math.abs(q.bpw - m.bpw) < 0.3 }));
    const kv = kvInfo(s);
    const ctx = [4096, 32768, 131072].filter(n => !s.maxPos || n <= s.maxPos * 1.01);
    if (s.maxPos && !ctx.includes(s.maxPos) && s.maxPos > 4096) ctx.push(s.maxPos);
    const kvRows = kv?.perTok ? ctx.map(n => [n, kv.perTok * n, kv.perTok * n / 2]) : [];
    return { dims: dimsOf(s), meta, bd, total, checks, sections: detailSections(s), mem, kvRows, kv };
  });
  const kfmt = n => n >= 1024 ? `${Math.round(n / 1024)}K` : n;
</script>

<section class="summary" aria-label="模型摘要">
  <div class="top"><span class="name">{app.id}</span>{#if s}<span class="arch">{s.arch}</span>{/if}{#if q}<span class="qtag" title={q.label}>{q.short}</span>{/if}</div>
  {#if d}
    <div class="dims">{#each d.dims as [k, v, tip]}<div title={tip}><span class="k">{k}</span><span class="v">{v}</span></div>{/each}</div>
    <p class="meta">{d.meta.join(" · ")}</p>
    <LayerStrip />
    <MoePanel />
    {#if q}
      <div class="quant">
        <span class="qh">量化：{q.label}</span>
        <span class="qn">Linear 權重以約 {q.bpw.toFixed(2)} bits / 權重存放（含 scale / zero point）；embedding、norm、{q.skip.length ? q.skip.join("、") + "、" : ""}router 等維持原本精度。計算圖上標 <b>{q.short}</b> 的是被量化的 Linear。</span>
      </div>
    {/if}
    <details class="more">
      <summary>參數與記憶體</summary>
      <div class="inner">
        <ParamBar by={d.bd.by} total={d.total} />
        <table class="mem">
          <thead><tr><th>權重格式</th><th>權重大小（估）</th></tr></thead>
          <tbody>{#each d.mem as m}<tr class:cur={m.cur}><td>{m.label}{m.cur ? "（目前）" : ""}</td><td>{fmtBytes(m.bytes)}</td></tr>{/each}</tbody>
        </table>
        {#if d.kvRows.length}
          <table class="mem">
            <thead><tr><th>KV cache（batch 1）</th><th>BF16</th><th>FP8</th></tr></thead>
            <tbody>{#each d.kvRows as [n, a, b]}<tr><td>{kfmt(n)} tokens</td><td>{fmtBytes(a)}</td><td>{fmtBytes(b)}</td></tr>{/each}</tbody>
          </table>
        {/if}
        <p class="note">只量化 Linear 權重，其他維持 16-bit；不含 activation 和框架額外開銷。{d.kv?.state ? `另有固定的線性 attention 狀態 ${fmtBytes(d.kv.state)}。` : ""}</p>
      </div>
    </details>
    <details class="specs-wrap" open><summary>架構細節</summary><SpecSections sections={q ? [...d.sections, ["量化", q.rows]] : d.sections} /></details>
    {#each d.checks as c}<span class={c.note ? "note" : c.ok ? "check ok" : "check bad"}>{c.text}</span>{/each}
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
  .dims{display:flex;flex-wrap:wrap;gap:8px 26px}
  .dims>div{display:flex;flex-direction:column}
  .k{color:var(--muted);font-size:.75rem}
  .v{font-family:var(--font-mono);font-size:1rem;font-weight:600;font-variant-numeric:tabular-nums}
  .meta{margin:0;font-size:.8rem;color:var(--muted)}
  .quant{display:flex;flex-direction:column;gap:2px;font-size:.82rem;border-left:3px solid var(--accent);padding-left:10px}
  .qh{font-weight:600}
  .qn{color:var(--muted)}
  .more>summary,.specs-wrap>summary{cursor:pointer;font-size:.85rem;color:var(--muted);width:fit-content}
  .inner{display:flex;flex-direction:column;gap:10px;margin-top:8px}
  .mem{border-collapse:collapse;font-size:.8rem;width:fit-content;max-width:100%}
  .mem th,.mem td{padding:2px 14px 2px 0;text-align:left;font-variant-numeric:tabular-nums}
  .mem th{color:var(--muted);font-weight:500;border-bottom:1px solid var(--line)}
  .mem tr.cur td{color:var(--accent);font-weight:600}
  .check{font-size:.82rem}
  .ok{color:var(--ok)} .bad{color:var(--warn)}
</style>
