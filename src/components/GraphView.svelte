<!-- 「計算圖」分頁：圖例 + 可以捲動的畫布 -->
<script>
  import { app } from "../lib/app.svelte.js";
  import GraphNode from "./GraphNode.svelte";
  let canvas = $state();
  // 換模型或切換展開模式時，水平捲到正中間
  $effect(() => {
    app.graph; app.mode;
    if (canvas) requestAnimationFrame(() => { canvas.scrollLeft = Math.max(0, (canvas.scrollWidth - canvas.clientWidth) / 2); });
  });
  const LEGEND = [["emb", "Embedding / 矩陣乘法"], ["attn", "Attention"], ["mlp", "MLP / MoE"], ["norm", "Normalization"], ["rope", "位置編碼"], ["sh", "形狀變換"]];
</script>

<div class="legend">
  {#each LEGEND as [k, l]}<span><i class="k-{k}"></i>{l}</span>{/each}
  <span>B = batch、T = 序列長度。點有 ▸ 的方塊可以展開計算步驟，<b class="qm">?</b> 是術語說明。</span>
</div>
<div class="canvas" bind:this={canvas}>
  {#if app.graph}
    <!-- stage：寬度 = 內容寬度，至少和畫布一樣寬；內容比畫布寬時可以完整捲動，不會被切掉一半 -->
    <div class="stage"><GraphNode n={app.graph} id="r" /></div>
  {:else}
    <p class="note">沒有可以畫的圖。</p>
  {/if}
</div>

<style>
  .legend{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:.78rem;color:var(--muted)}
  .legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px;border:1px solid}
  .qm{display:inline-grid;place-items:center;width:14px;height:14px;border-radius:50%;border:1px solid var(--line);font-size:.64rem;background:var(--panel)}
  .canvas{background:var(--panel);border:1px solid var(--line);border-radius:10px;overflow:auto;padding:24px 16px;min-width:0;max-height:max(480px,calc(100vh - 140px))}
  .stage{width:max-content;min-width:100%;display:flex;flex-direction:column;align-items:center;padding-inline:8px}
</style>
