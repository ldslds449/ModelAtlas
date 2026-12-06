<!-- 「計算圖」分頁：圖例 + 可以捲動的畫布 -->
<script>
  import { app } from "../lib/app.svelte.js";
  import GraphNode from "./GraphNode.svelte";
  import { pan } from "../lib/pan.js";
  import ZoomCtl from "./ZoomCtl.svelte";
  import { searchGraph } from "../lib/graphSearch.js";
  import { tick } from "svelte";

  // 圖內搜尋：打字即時找，Enter / ↓ 下一個，Shift+Enter / ↑ 上一個
  let q = $state(""), cur = $state(0), searched = $state(false);
  const hits = $derived(searchGraph(app.graph, q));
  $effect(() => { app.graph; q = ""; });
  async function go(i) {
    if (!hits.length) return;
    cur = (i + hits.length) % hits.length;
    const h = hits[cur];
    for (const a of h.anc) app.open.set(a, true);
    await tick();
    const el = canvas?.querySelector(`[data-gid="${h.id}"]`);
    if (!el) return;
    el.scrollIntoView({ block: "center", inline: "center", behavior: "smooth" });
    el.classList.remove("flash"); void el.offsetWidth; el.classList.add("flash");
    setTimeout(() => el.classList.remove("flash"), 1800);
  }
  function key(e) {
    if (e.key === "Enter" || e.key === "ArrowDown") { e.preventDefault(); go(e.shiftKey ? cur - 1 : e.key === "Enter" && !searched ? 0 : cur + 1); searched = true; }
    else if (e.key === "ArrowUp") { e.preventDefault(); go(cur - 1); }
    else if (e.key === "Escape") q = "";
  }

  let canvas = $state(), inner = $state(), zoom = $state(1);
  // 整張圖（未縮放時）的寬度剛好放進畫布的比例
  const fit = () => inner ? (canvas.clientWidth - 48) / (inner.getBoundingClientRect().width / zoom) : 1;
  // 換模型或切換展開模式時，水平捲到正中間
  $effect(() => {
    app.graph; app.mode; zoom;
    if (canvas) requestAnimationFrame(() => { canvas.scrollLeft = Math.max(0, (canvas.scrollWidth - canvas.clientWidth) / 2); });
  });
  // 和圖上方塊的 kind 一一對應（見 src/lib/graph/ir.js）
  // 同色的類別合成一項，避免圖例出現兩個看起來一樣的色塊
  const LEGEND = [["emb", "Embedding / Linear / LM Head"], ["attn", "Attention / Softmax / 路由"], ["mlp", "MLP / MoE"],
    ["norm", "Normalization"], ["rope", "位置編碼"], ["sh", "逐元素 / 形狀變換"], ["io", "輸入 / 輸出"]];
</script>

<div class="find" role="search">
  <input class="input" type="search" bind:value={q} placeholder="在圖上找：例如 q_proj、RMSNorm、lm_head、expert" aria-label="在計算圖上搜尋"
    oninput={() => { searched = false; cur = 0; }} onkeydown={key} />
  {#if q.trim()}
    <span class="cnt" aria-live="polite">{hits.length ? `${searched ? cur + 1 : "—"} / ${hits.length}` : "找不到"}</span>
    <button class="btn sm" type="button" disabled={!hits.length} aria-label="上一個" onclick={() => { go(searched ? cur - 1 : hits.length - 1); searched = true; }}>↑</button>
    <button class="btn sm" type="button" disabled={!hits.length} aria-label="下一個" onclick={() => { go(searched ? cur + 1 : 0); searched = true; }}>↓</button>
  {/if}
  {#if app.graph}<span class="zr"><ZoomCtl bind:zoom {fit} /></span>{/if}
</div>
<div class="legend">
  <div class="keys">{#each LEGEND as [k, l]}<span><i class="sw k-{k}"></i>{l}</span>{/each}</div>
  <span class="hint">B = batch、T = 序列長度。點有 ▸ 的方塊可以展開計算步驟，<b class="qm">?</b> 是術語說明。按住左鍵或中鍵拖曳可以平移，右上方的按鈕可以縮放。</span>
</div>
<div class="cw">
  <div class="canvas" bind:this={canvas} use:pan>
    {#if app.graph}
      <!-- stage：寬度 = 內容寬度，至少和畫布一樣寬；內容比畫布寬時可以完整捲動，不會被切掉一半 -->
      <div class="stage"><div class="zoom" bind:this={inner} style:zoom={zoom}><GraphNode n={app.graph} id="r" /></div></div>
    {:else}
      <p class="note">沒有可以畫的圖。</p>
    {/if}
  </div>
</div>

<style>
  .find{display:flex;gap:6px;align-items:center;flex-wrap:wrap}
  .find .input{flex:1 1 220px;max-width:420px;font-size:.85rem;padding:5px 10px}
  .zr{margin-left:auto}
  .cnt{font-size:.8rem;color:var(--muted);font-variant-numeric:tabular-nums;min-width:4.5em}
  .legend{display:flex;flex-direction:column;gap:6px;font-size:.78rem;color:var(--muted)}
  .keys{display:flex;flex-wrap:wrap;gap:6px 16px;color:var(--fg)}
  .keys span{display:inline-flex;align-items:center;gap:6px}
  /* 縮小版的方塊：和圖上一樣的邊框、底色、左側色條 */
  .sw{display:inline-block;width:16px;height:16px;border-radius:4px;background:var(--c);border:1.5px solid var(--c);flex:none}
  .sw.k-io{background:transparent;border:1.5px dashed var(--sh)}
  .qm{display:inline-grid;place-items:center;width:14px;height:14px;border-radius:50%;border:1px solid var(--line);font-size:.64rem;background:var(--panel)}
  .cw{position:relative;min-width:0}
  .zoom{display:flex;flex-direction:column;align-items:center}
  .canvas{background:var(--panel);border:1px solid var(--line);border-radius:10px;overflow:auto;padding:24px 16px;min-width:0;max-height:max(480px,calc(100vh - 140px))}
  .stage{width:max-content;min-width:100%;display:flex;flex-direction:column;align-items:center;padding-inline:8px}
</style>
