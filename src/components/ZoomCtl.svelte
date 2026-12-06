<!--
  縮放按鈕（放在畫布上方的工具列，不蓋住畫布和捲軸）：− / 比例 / +。計算圖和 Trace 共用，操作方式一致。
  比例按鈕兩用：不是 100% 時回到 100%；已經是 100% 時縮到「整張圖剛好放進畫布寬度」（不會超過 100%）。
  fit() 由外層算出那個比例。
-->
<script>
  let { zoom = $bindable(1), fit, min = 0.3, max = 2 } = $props();
  const clamp = z => Math.round(Math.min(max, Math.max(min, z)) * 100) / 100;
  const step = d => { zoom = clamp(zoom * d); };
  const at100 = $derived(zoom === 1);
  const pctLabel = $derived(at100 && fit ? "縮到符合寬度" : "回到 100%");
  function pct() { zoom = at100 && fit ? clamp(Math.min(1, fit())) : 1; }
</script>

<div class="seg zc" role="group" aria-label="縮放">
  <button type="button" aria-label="縮小" title="縮小" disabled={zoom <= min} onclick={() => step(1 / 1.25)}>−</button>
  <button type="button" class="pct" aria-label="{Math.round(zoom * 100)}%，{pctLabel}" title={pctLabel} onclick={pct}>{Math.round(zoom * 100)}%</button>
  <button type="button" aria-label="放大" title="放大" disabled={zoom >= max} onclick={() => step(1.25)}>+</button>
</div>

<style>
  .zc>button{color:var(--fg)}
  .pct{min-width:3.2em;text-align:center;color:var(--muted)!important;font-family:var(--font-mono)}
</style>
