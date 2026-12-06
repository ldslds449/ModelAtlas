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
  // 換模型或切換展開模式時，水平捲到正中間。
  // 窄畫布（手機）改成靠左：群組標題和左側內容是靠左排的，置中會把它們切掉；往右滑就能看到其餘部分
  $effect(() => {
    app.graph; app.mode; zoom;
    if (canvas) requestAnimationFrame(() => {
      canvas.scrollLeft = canvas.clientWidth < 600 ? 0 : Math.max(0, (canvas.scrollWidth - canvas.clientWidth) / 2);
    });
  });
  // 圖比畫布寬（例如多模態的圖有文字、圖片兩條輸入）時，右緣淡出，提示往右還有內容；捲到底就拿掉
  let more = $state(false);
  const edge = () => { if (canvas) more = canvas.scrollWidth - canvas.clientWidth - canvas.scrollLeft > 4; };
  $effect(() => {
    app.graph; app.mode; zoom; app.open.size;
    if (!canvas) return;
    const ro = new ResizeObserver(edge); ro.observe(canvas); if (inner) ro.observe(inner);
    requestAnimationFrame(edge);
    return () => ro.disconnect();
  });
  // 圖例預設收起（方塊上已經寫了名稱，顏色是輔助），只留一排色塊當按鈕；打開與否記在這個瀏覽器
  let legendOpen = $state((() => { try { return localStorage.getItem("graph_legend") === "1"; } catch (_) { return false; } })());
  function toggleLegend() { legendOpen = !legendOpen; try { localStorage.setItem("graph_legend", legendOpen ? "1" : "0"); } catch (_) {} }
  // 和圖上方塊的 kind 一一對應（見 src/lib/graph/ir.js）
  // 同色的類別合成一項，避免圖例出現兩個看起來一樣的色塊
  const LEGEND = [["emb", "Embedding / Linear / LM Head"], ["attn", "Attention / Softmax / 路由"], ["mlp", "MLP / MoE"],
    ["norm", "Normalization"], ["rope", "位置編碼"], ["sh", "逐元素 / 形狀變換"], ["io", "輸入 / 輸出"]];
</script>

<div class="find" role="search">
  <input class="input" type="search" bind:value={q} placeholder="在圖上找，例如 q_proj" aria-label="在計算圖上搜尋"
    oninput={() => { searched = false; cur = 0; }} onkeydown={key} />
  {#if q.trim()}
    <span class="cnt" aria-live="polite">{hits.length ? `${searched ? cur + 1 : "—"} / ${hits.length}` : "找不到"}</span>
    <button class="btn sm" type="button" disabled={!hits.length} aria-label="上一個" title="上一個（Shift+Enter）" onclick={() => { go(searched ? cur - 1 : hits.length - 1); searched = true; }}>↑</button>
    <button class="btn sm" type="button" disabled={!hits.length} aria-label="下一個" title="下一個（Enter）" onclick={() => { go(searched ? cur + 1 : 0); searched = true; }}>↓</button>
  {/if}
  {#if app.graph}
    <span class="zr">
      <button type="button" class="lgb" aria-expanded={legendOpen} aria-controls="graph-legend" onclick={toggleLegend}>
        <span class="mini" aria-hidden="true">{#each LEGEND as [k]}<i class="sw k-{k}"></i>{/each}</span>圖例
      </button>
      <ZoomCtl bind:zoom {fit} />
    </span>
  {/if}
</div>
{#if legendOpen}
  <div class="legend" id="graph-legend">
    <div class="sws">{#each LEGEND as [k, l]}<span><i class="sw k-{k}"></i>{l}</span>{/each}</div>
    <span class="dims mono" title="形狀標記裡的符號">B batch · T 序列長度</span>
  </div>
{/if}
<div class="cw">
  <div class="canvas" bind:this={canvas} use:pan onscroll={edge}>
    {#if app.graph}
      <!-- stage：寬度 = 內容寬度，至少和畫布一樣寬；內容比畫布寬時可以完整捲動，不會被切掉一半 -->
      <div class="stage"><div class="zoom" bind:this={inner} style:zoom={zoom}><GraphNode n={app.graph} id="r" /></div></div>
    {:else}
      <p class="note">沒有可以畫的圖。</p>
    {/if}
  </div>
  {#if more}<span class="more" aria-hidden="true"></span>{/if}
</div>

<style>
  .find{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
  .find .input{flex:1 1 200px;max-width:320px;font-size:var(--fs-ui);padding:4px 10px}
  .zr{margin-left:auto;display:flex;align-items:center;gap:8px}
  .lgb{all:unset;cursor:pointer;display:inline-flex;align-items:center;gap:8px;padding:4px 8px;border-radius:var(--r);font-size:var(--fs-label);color:var(--muted)}
  .lgb:hover{color:var(--fg);background:var(--bg)}
  .lgb[aria-expanded="true"]{color:var(--fg)}
  .lgb:focus-visible{outline:2px solid var(--accent);outline-offset:-2px}
  .mini{display:inline-flex;gap:2px}
  .mini .sw{width:6px;height:10px}
  @media (pointer:coarse){ .lgb{min-height:38px;box-sizing:border-box} }
  .cnt{font-size:var(--fs-label);color:var(--muted);font-variant-numeric:tabular-nums;min-width:4.5em}
  .legend{display:flex;flex-wrap:wrap;align-items:flex-end;justify-content:space-between;gap:4px 24px;font-size:var(--fs-meta);color:var(--muted)}
  .sws{display:flex;flex-wrap:wrap;gap:4px 16px;min-width:0}
  .legend span{display:inline-flex;align-items:center;gap:6px}
  .dims{flex:none;margin-left:auto;font-size:var(--fs-meta)}
  /* 縮小版的方塊：和圖上的左側色條同色 */
  .sw{display:inline-block;width:10px;height:10px;border-radius:var(--r-xs);background:var(--c);flex:none}
  .sw.k-io{background:transparent;border:1px dashed var(--edge)}
  .cw{position:relative;min-width:0}
  .more{position:absolute;top:1px;right:1px;bottom:1px;width:32px;pointer-events:none;border-radius:0 var(--r-lg) var(--r-lg) 0;background:linear-gradient(to right,transparent,var(--panel))}
  .zoom{display:flex;flex-direction:column;align-items:center}
  .canvas{background:var(--panel);border:1px solid var(--line);border-radius:var(--r-lg);overflow:auto;padding:24px 16px;min-width:0;max-height:max(480px,calc(100vh - 140px))}
  /* 手機、平板：畫布不限高、不攔截捲動，手指上下滑就是捲整頁（橫向太寬時仍可在畫布內左右滑） */
  @media (max-width:760px), (pointer:coarse){ .canvas{max-height:none;overscroll-behavior:auto} }
  /* 手機：畫布內距縮小，讓多數純文字模型的圖不需要橫向捲動 */
  @media (max-width:560px){ .canvas{padding:16px 4px} .stage{padding-inline:0} }
  .stage{width:max-content;min-width:100%;display:flex;flex-direction:column;align-items:center;padding-inline:8px}
</style>
