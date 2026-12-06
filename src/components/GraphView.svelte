<!-- 「計算圖」分頁：圖例 + 可以捲動的畫布 -->
<script>
  import { app } from "../lib/app.svelte.js";
  import GraphNode from "./GraphNode.svelte";
  import { pan } from "../lib/pan.js";
  let canvas = $state();
  // 換模型或切換展開模式時，水平捲到正中間
  $effect(() => {
    app.graph; app.mode;
    if (canvas) requestAnimationFrame(() => { canvas.scrollLeft = Math.max(0, (canvas.scrollWidth - canvas.clientWidth) / 2); });
  });
  // 和圖上方塊的 kind 一一對應（見 src/lib/graph/ir.js）
  // 同色的類別合成一項，避免圖例出現兩個看起來一樣的色塊
  const LEGEND = [["emb", "Embedding / Linear / LM Head"], ["attn", "Attention / Softmax / 路由"], ["mlp", "MLP / MoE"],
    ["norm", "Normalization"], ["rope", "位置編碼"], ["sh", "逐元素 / 形狀變換"], ["io", "輸入 / 輸出"]];
</script>

<div class="legend">
  <div class="keys">{#each LEGEND as [k, l]}<span><i class="sw k-{k}"></i>{l}</span>{/each}</div>
  <span class="hint">B = batch、T = 序列長度。點有 ▸ 的方塊可以展開計算步驟，<b class="qm">?</b> 是術語說明。按住左鍵或中鍵拖曳可以平移。</span>
</div>
<div class="canvas" bind:this={canvas} use:pan>
  {#if app.graph}
    <!-- stage：寬度 = 內容寬度，至少和畫布一樣寬；內容比畫布寬時可以完整捲動，不會被切掉一半 -->
    <div class="stage"><GraphNode n={app.graph} id="r" /></div>
  {:else}
    <p class="note">沒有可以畫的圖。</p>
  {/if}
</div>

<style>
  .legend{display:flex;flex-direction:column;gap:6px;font-size:.78rem;color:var(--muted)}
  .keys{display:flex;flex-wrap:wrap;gap:6px 16px;color:var(--fg)}
  .keys span{display:inline-flex;align-items:center;gap:6px}
  /* 縮小版的方塊：和圖上一樣的邊框、底色、左側色條 */
  .sw{display:inline-block;width:16px;height:16px;border-radius:4px;background:var(--c);border:1.5px solid var(--c);flex:none}
  .sw.k-io{background:transparent;border:1.5px dashed var(--sh)}
  .qm{display:inline-grid;place-items:center;width:14px;height:14px;border-radius:50%;border:1px solid var(--line);font-size:.64rem;background:var(--panel)}
  .canvas{background:var(--panel);border:1px solid var(--line);border-radius:10px;overflow:auto;padding:24px 16px;min-width:0;max-height:max(480px,calc(100vh - 140px))}
  .stage{width:max-content;min-width:100%;display:flex;flex-direction:column;align-items:center;padding-inline:8px}
</style>
