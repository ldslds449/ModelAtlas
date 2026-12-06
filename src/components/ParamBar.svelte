<!-- 參數分布長條圖 + 圖例 -->
<script>
  import { fmtP, fmtPct } from "../lib/format.js";
  import { PCATS } from "../lib/summary.js";
  let { by, total } = $props();
  const segs = $derived(PCATS.filter(([k]) => by[k] > 0));
</script>

<div class="pbar" role="img" aria-label="參數分布：{segs.map(([k, l]) => `${l} ${fmtP(by[k])}`).join("、")}">
  {#each segs as [k, l, c]}<span style:flex={by[k]} style:background="var(--{c})" title="{l}：{fmtP(by[k])}"></span>{/each}
</div>
<div class="plegend">
  {#each segs as [k, l, c]}<span><i style:background="var(--{c})"></i>{l} <b>{fmtP(by[k])}</b> <span class="pct">{fmtPct(by[k] / total)}</span></span>{/each}
</div>

<style>
  .pbar{display:flex;height:10px;border-radius:var(--r-sm);overflow:hidden;gap:2px;background:var(--line)}
  .pbar>span{min-width:2px}
  .plegend{display:flex;flex-wrap:wrap;gap:4px 16px;font-size:var(--fs-label)}
  .plegend i{display:inline-block;width:10px;height:10px;border-radius:var(--r-xs);margin-right:6px;vertical-align:baseline}
  .plegend b{font-weight:600;font-variant-numeric:tabular-nums}
  .pct{color:var(--muted);font-variant-numeric:tabular-nums}
</style>
