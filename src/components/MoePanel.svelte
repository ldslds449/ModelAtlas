<!-- MoE 的參數：路由、expert 大小、shared expert、啟用參數、MoE / dense 層數 -->
<script>
  import { app, openTerm } from "../lib/app.svelte.js";
  import { moeStats } from "../lib/summary.js";
  import { fmtP } from "../lib/format.js";

  const s = $derived(app.spec);
  const m = $derived(s?.moe);
  const st = $derived(m ? moeStats(s, app.tensors) : null);
  const pct = (a, b) => `${(a / b * 100).toFixed(1)}%`;
  const rows = $derived.by(() => {
    if (!m || !st) return [];
    const H = s.H;
    return [
      ["路由", `每個 token 從 ${m.E} 個 expert 選 ${m.k} 個${m.sharedI ? `，另外 ${m.sharedN > 1 ? m.sharedN + " 個" : ""} shared expert 每個 token 都用` : ""}`],
      ["Expert 大小", `${H} → ${m.I} → ${H}（gate / up / down）· 每個 ${fmtP(st.perExpert)} 參數`],
      m.sharedI && ["Shared expert", `${H} → ${m.sharedI} → ${H}${m.sharedGate ? " · 有 sigmoid gate" : ""} · 每層 ${fmtP(st.shared / st.nMoe)}`],
      ["Router", `Linear ${H} → ${m.E} · ${m.router === "sigmoid" ? "sigmoid" : "softmax"}${m.normTopk === true ? " · top-k 權重重新正規化" : m.normTopk === false ? " · top-k 權重不重新正規化" : ""}${m.scale ? ` · × ${m.scale}` : ""}`],
      m.nGroup && ["分組路由", `${m.E} 個 expert 分成 ${m.nGroup} 組，先選 ${m.topkGroup} 組，再從裡面選 ${m.k} 個`],
      ["層", st.nDense ? `${st.nMoe} 層 MoE、${st.nDense} 層 dense FFN（${s.I}）` : `${st.nMoe} 層全部是 MoE`],
      ["Expert 參數", `${fmtP(st.experts)}，佔全部的 ${pct(st.experts, st.total)}`],
      ["每 token 啟用", `${fmtP(st.active)}（${pct(st.active, st.total)}）${st.lookup ? " · 不含 n-gram 查表" : ""}`],
      m.auxCoef != null && ["負載平衡 loss", `係數 ${m.auxCoef}（訓練時讓 token 平均分到各 expert）`],
    ].filter(Boolean);
  });
  // 示意：E 格裡亮 k 格；expert 太多時縮成一條比例
  const cells = $derived(m && m.E <= 256 ? Array.from({ length: m.E }, (_, i) => i < m.k) : null);
</script>

{#if m && st}
  <div class="moe">
    <div class="hd">
      <span class="t">MoE</span>
      <span class="big">{m.E} 選 {m.k}{m.sharedI ? " + shared" : ""}</span>
      <span class="muted">稀疏度 {pct(m.k, m.E)}</span>
      <button type="button" class="q" onclick={() => openTerm("moe")} aria-label="說明：Mixture of Experts">?</button>
    </div>
    <div class="viz" aria-hidden="true">
      {#if cells}
        <div class="grid">{#each cells as on}<span class:on></span>{/each}</div>
      {:else}
        <div class="bar"><span style:width={pct(m.k, m.E)}></span></div>
      {/if}
      {#if m.sharedI}<span class="plus">+</span><div class="grid">{#each Array(m.sharedN || 1) as _}<span class="sh"></span>{/each}</div>{/if}
    </div>
    <div class="lgd">
      <span><i class="on"></i>這個 token 選到的 {m.k} 個 expert（示意）</span>
      <span><i></i>沒選到的 {m.E - m.k} 個</span>
      {#if m.sharedI}<span><i class="sh"></i>shared expert（每個 token 都用）</span>{/if}
    </div>
    <dl>{#each rows as [k, v]}<dt>{k}</dt><dd>{v}</dd>{/each}</dl>
  </div>
{/if}

<style>
  .moe{border:1px solid var(--line);border-left:3px solid var(--mlp);border-radius:8px;padding:10px 12px;display:flex;flex-direction:column;gap:8px}
  .hd{display:flex;flex-wrap:wrap;align-items:baseline;gap:4px 12px}
  .t{font-size:.75rem;color:var(--muted);font-weight:600;letter-spacing:.05em}
  .big{font-family:var(--font-mono);font-weight:600}
  .muted{font-size:.78rem;color:var(--muted)}
  .q{width:16px;height:16px;border-radius:50%;border:1px solid var(--line);background:var(--panel);color:var(--muted);font-size:.66rem;cursor:pointer;padding:0;align-self:center}
  .q:hover{color:var(--accent);border-color:var(--accent)}
  .viz{display:flex;align-items:flex-start;gap:8px;max-width:720px}
  .grid{display:flex;flex-wrap:wrap;gap:2px;min-width:0}
  .grid>span,.lgd i{width:8px;height:8px;border-radius:2px;background:var(--line);display:inline-block}
  .grid>span.on,.lgd i.on{background:var(--mlp)}
  .grid>span.sh,.lgd i.sh{background:var(--rope)}
  .plus{font-size:.8rem;line-height:8px;color:var(--muted)}
  .lgd{display:flex;flex-wrap:wrap;gap:2px 14px;font-size:.74rem;color:var(--muted)}
  .lgd span{display:inline-flex;align-items:center;gap:5px}
  .bar{flex:1;height:8px;border-radius:4px;background:var(--line);overflow:hidden}
  .bar span{display:block;height:100%;background:var(--mlp);min-width:3px}
  dl{display:grid;grid-template-columns:max-content 1fr;gap:3px 14px;margin:0;font-size:.82rem}
  dt{color:var(--muted)}
  dd{margin:0}
  @media (max-width:560px){ dl{grid-template-columns:1fr} dt{margin-top:4px} }
</style>
