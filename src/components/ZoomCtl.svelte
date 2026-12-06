<!--
  縮放按鈕（放在畫布上方的工具列，不蓋住畫布和捲軸）：− / 比例 / + / 符合寬度。計算圖和 Trace 共用，操作方式一致。
  點比例數字回到 100%。fit() 由外層算出「整張圖剛好放進畫布寬度」的比例。
-->
<script>
  let { zoom = $bindable(1), fit, min = 0.3, max = 2 } = $props();
  const step = d => { zoom = Math.round(Math.min(max, Math.max(min, zoom * d)) * 100) / 100; };
</script>

<div class="zc" role="group" aria-label="縮放">
  <button type="button" aria-label="縮小" title="縮小" disabled={zoom <= min} onclick={() => step(1 / 1.25)}>−</button>
  <button type="button" class="pct" title="回到 100%" onclick={() => (zoom = 1)}>{Math.round(zoom * 100)}%</button>
  <button type="button" aria-label="放大" title="放大" disabled={zoom >= max} onclick={() => step(1.25)}>+</button>
  {#if fit}<button type="button" class="fit" title="整張圖太寬時，縮小到寬度剛好放進畫面（不會放大超過 100%）" onclick={() => (zoom = Math.round(Math.min(1, Math.max(min, fit())) * 100) / 100)}>符合寬度</button>{/if}
</div>

<style>
  .zc{display:inline-flex;flex:none;border:1px solid var(--line);border-radius:7px;background:var(--panel);overflow:hidden}
  button{all:unset;cursor:pointer;padding:3px 9px;font-size:.8rem;color:var(--fg);line-height:1.4}
  button + button{border-left:1px solid var(--line)}
  button:hover:not(:disabled){background:var(--bg)}
  button:disabled{opacity:.4;cursor:default}
  button:focus-visible{outline:2px solid var(--accent);outline-offset:-2px}
  .pct{min-width:3.2em;text-align:center;font-variant-numeric:tabular-nums;color:var(--muted)}
</style>
