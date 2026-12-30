<!-- MoE 的參數：路由、expert 大小、shared expert、啟用參數、MoE / dense 層數 -->
<script>
  import { app, openTerm } from "../lib/app.svelte.js";
  import { moeStats } from "../lib/summary.js";
  import { fmtP } from "../lib/format.js";
  import { px, dev } from "../lib/pixel.svelte.js";
  import Cells from "./Cells.svelte";

  const s = $derived(app.spec);
  const m = $derived(s?.moe);
  const st = $derived(m ? moeStats(s, app.tensors) : null);
  const pct = (a, b) => `${(a / b * 100).toFixed(1)}%`;
  const rows = $derived.by(() => {
    if (!m || !st) return [];
    const H = s.H, h = m.heads ? m.inner / m.heads : H;   // multi-head MoE：expert 只處理一個 head 的維度
    return [
      ["Routing", `${m.heads ? `向量切成 ${m.heads} 個 head，每個 head 從自己的` : "每個 token 從"} ${m.E} 個 expert 選 ${m.k} 個${m.sharedI ? `，另外 ${m.sharedN > 1 ? m.sharedN + " 個" : ""} shared expert 每個 token 都用` : ""}`],
      ["Expert size", `${h} → ${m.I} → ${h}（gate / up / down）· 每個 ${fmtP(st.perExpert / (m.heads ?? 1))} 參數`],
      m.sharedI && ["Shared expert", `${H} → ${m.sharedI} → ${H}${m.sharedGate ? " · 有 sigmoid gate" : ""} · 每層 ${fmtP(st.shared / st.nMoe)}`],
      ["Router", `Linear ${h} → ${m.E} · ${m.router === "sigmoid" ? "sigmoid" : "softmax"}${m.normTopk === true ? " · top-k 權重重新正規化" : m.normTopk === false ? " · top-k 權重不重新正規化" : ""}${m.scale ? ` · × ${m.scale}` : ""}`],
      m.nGroup && ["Group routing", `${m.E} 個 expert 分成 ${m.nGroup} 組，先選 ${m.topkGroup} 組，再從裡面選 ${m.k} 個`],
      ["Layers", st.nDense ? `${st.nMoe} 層 MoE、${st.nDense} 層 dense FFN（${s.I}）` : `${st.nMoe} 層全部是 MoE`],
      ["Expert params", `${fmtP(st.experts)}，佔全部的 ${pct(st.experts, st.total)}`],
      ["Active per token", `${fmtP(st.active)}（${pct(st.active, st.total)}）${st.lookup ? " · 不含 n-gram 查表" : ""}`],
      m.auxCoef != null && ["Load-balancing loss", `係數 ${m.auxCoef}（訓練時讓 token 平均分到各 expert）`],
    ].filter(Boolean);
  });
  // 示意：E 格裡亮 k 格；expert 太多時縮成一條比例
  const cells = $derived(m && m.E <= 256
    ? Array.from({ length: m.E }, (_, i) => i < m.k ? { color: "mlp", solid: true } : { color: "moe-inactive", solid: true }) : null);
  const shared = $derived(m?.sharedI ? Array.from({ length: m.sharedN || 1 }, () => ({ color: "mlp", ring: true })) : []);
  // 一排放幾格：用實體像素算，和 Cells 的取整方式一樣
  let vw = $state(0);
  // 量整個 .viz 的寬度，扣掉右邊「+ shared」的位置
  const cols = $derived.by(() => {
    if (!vw) return 64;
    const room = vw - (shared.length ? 24 + shared.length * 10 : 0);
    return Math.max(8, Math.floor((Math.floor(room * px.dpr) + dev(2)) / (dev(8) + dev(2))));
  });
</script>

{#if m && st}
  <div class="moe">
    <div class="left">
    <div class="hd">
      <span class="t">MoE</span>
      <span class="big">{m.E} 選 {m.k}{m.sharedI ? " + shared" : ""}</span>
      <span class="muted">稀疏度 {pct(m.k, m.E)}</span>
      <button type="button" class="q" onclick={() => openTerm("moe")} aria-label="說明：Mixture of Experts">?</button>
    </div>
    <div class="viz" bind:clientWidth={vw}>
      <div class="main">
        {#if cells}
          <Cells items={cells} {cols} label="{m.E} 個 expert 裡選 {m.k} 個" />
        {:else}
          <div class="bar" aria-hidden="true"><span style:width={pct(m.k, m.E)}></span></div>
        {/if}
      </div>
      {#if shared.length}<span class="plus" aria-hidden="true">+</span><Cells items={shared} label="shared expert" />{/if}
    </div>
    <div class="lgd">
      <span><i class="on"></i>這個 token 選到的 {m.k} 個 expert（示意）</span>
      <span><i></i>沒選到的 {m.E - m.k} 個</span>
      {#if m.sharedI}<span><i class="sh"></i>shared expert（每個 token 都用）</span>{/if}
    </div>
    </div>
    <dl>{#each rows as [k, v]}<dt>{k}</dt><dd>{v}</dd>{/each}</dl>
  </div>
{/if}

<style>
  .moe{display:grid;grid-template-columns:minmax(0,1fr);gap:12px 28px}
  .left{display:flex;flex-direction:column;gap:8px;min-width:0}
  @media (min-width:1000px){ .moe{grid-template-columns:minmax(0,1fr) minmax(0,1fr)} }
  .hd{display:flex;flex-wrap:wrap;align-items:baseline;gap:4px 12px}
  .moe{--moe-inactive:color-mix(in srgb,var(--line) 82%,var(--edge))}
  .t{font-size:var(--fs-label);color:var(--muted);font-weight:500}
  .big{font-family:var(--font-mono);font-weight:500}
  .muted{font-size:var(--fs-label);color:var(--muted)}
  .q{width:16px;height:16px;border-radius:50%;border:1px solid var(--line);background:var(--panel);color:var(--muted);font-size:var(--fs-meta);cursor:pointer;padding:0;align-self:center}
  .q:hover{color:var(--accent);border-color:var(--accent)}
  .viz{display:flex;align-items:flex-start;gap:8px;max-width:720px}
  .main{flex:0 1 auto;min-width:0;max-width:100%}
  .viz:has(.bar) .main{flex:1}
  .lgd i{width:8px;height:8px;border-radius:var(--r-xs);background:var(--moe-inactive);display:inline-block}
  .lgd i.on{background:var(--mlp)}
  .lgd i.sh{background:var(--mlp-bg);box-shadow:inset 0 0 0 1.5px var(--mlp)}
  .plus{font-size:var(--fs-label);line-height:8px;color:var(--muted)}
  .lgd{display:flex;flex-wrap:wrap;gap:2px 14px;font-size:var(--fs-label);color:var(--muted)}
  .lgd span{display:inline-flex;align-items:center;gap:5px}
  .bar{flex:1;height:8px;border-radius:4px;background:var(--line);overflow:hidden}
  .bar span{display:block;height:100%;background:var(--mlp);min-width:3px}
  dl{display:grid;grid-template-columns:max-content 1fr;gap:5px 14px;margin:0;font-size:var(--fs-label);line-height:1.5;align-content:start}
  dt{color:var(--muted)}
  dd{margin:0}
  @media (max-width:560px){ dl{grid-template-columns:1fr} dt{margin-top:4px} }
</style>
