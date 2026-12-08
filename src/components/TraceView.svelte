<!-- 「Trace」分頁：GitHub Actions 預先跑好的 forward trace，用 ELK 排版成 SVG -->
<script>
  import { app, loadFullTrace } from "../lib/app.svelte.js";
  import { pan } from "../lib/pan.js";
  import ZoomCtl from "./ZoomCtl.svelte";
  import Toggle from "./Toggle.svelte";
  import { commitUrl } from "../lib/hf.js";
  import { TR, layoutTrace, resetTrace, collapseModule } from "../lib/trace.js";

  let redraw = $state(0), result = $state.raw(null), busy = $state(false);
  let hideShape = $state(true), hideAux = $state(true), zoom = $state(1), canvasEl = $state();
  let seq = 0;
  const bump = () => redraw++;

  // 完整的 trace 和 ELK 都很大：分頁打開時才讀、才排版（換模型時不用先下載）
  const active = $derived(app.tab === "trace");
  $effect(() => { if (active && app.trace.status === "ok" && !app.trace.g) loadFullTrace(); });
  $effect(() => {
    app.traceVer; redraw; hideShape; hideAux;
    if (!TR.g || TR.id !== app.id) { result = null; return; }
    if (!active) return;   // 切走時保留上次的結果，回來不用重排
    TR.hideShape = hideShape; TR.hideAux = hideAux;
    const my = ++seq; busy = true;
    layoutTrace().then(r => { if (my === seq) { result = r; busy = false; } });
  });

  function click(ev){
    const nd = ev.target.closest(".tn");
    if (nd){ const inf = result?.infos.get(nd.dataset.id); if (inf?.click){ inf.click(); bump(); } return; }
    const c = ev.target.closest(".tc");
    if (c && ev.target.classList.contains("tc-l")){ collapseModule(c.dataset.c); bump(); }
  }
  function keydown(ev){ if ((ev.key === "Enter" || ev.key === " ") && ev.target.closest?.(".tn-mod")){ ev.preventDefault(); click(ev); } }
  const g = $derived(app.trace.g);
</script>

<div class="tv">
  <div class="tools">
    <Toggle bind:checked={hideShape} label="隱藏形狀運算" />
    <Toggle bind:checked={hideAux} label="隱藏位置編碼與 mask" />
    <span class="spacer"></span>
    <button class="btn" type="button" title="把展開、收合的模組還原成一開始的樣子" onclick={() => { if (TR.p){ resetTrace(); zoom = 1; bump(); } }}>還原</button>
    {#if g && result && !result.error}<ZoomCtl bind:zoom fit={() => (canvasEl.clientWidth - 32) / result.W} />{/if}
  </div>

  <p class="note">
    {#if app.trace.status === "loading" || (app.trace.status === "ok" && !g)}正在讀取 trace…
    {:else if app.trace.status === "nofetch"}讀不到 <code>graphs/</code> 資料夾。直接用檔案開啟網頁時，瀏覽器不允許讀取旁邊的檔案；請放到網站上，或執行 <code>npm run dev</code> / <code>npm run preview</code>。
    {:else if app.trace.status === "notlisted"}<b>{app.id}</b> 還沒有 trace。在 <code>models/{app.id}.json</code> 設 <code>"trace": true</code> 並 push，GitHub Actions 會自動產生；或在本機執行 <code>python tools/trace_model.py {app.id}</code>。
    {:else if g}
      <code>{g.model_class}</code> 的一次 forward：{#if g.image_tokens}1 張 {g.image_size.join("×")} 的圖（{g.image_tokens} 個影像 token）加文字，{/if}B = {g.batch}、T = {g.seq}，{g.nodes.length} 個運算。
      {#if g.vision_skipped}<b>這個模型的視覺部分沒辦法 trace，只畫了語言模型</b>（{g.vision_skipped}）。{/if}
      Transformers {g.transformers || ""} · {(g.traced_at || "").slice(0, 10)}{#if g.revision} · config 取自 Hugging Face commit <a href={commitUrl(app.id, g.revision)} target="_blank" rel="noopener" title={g.revision}><code>{g.revision.slice(0, 7)}</code></a>{/if}{g.config_source === "local" ? " · 由本機 config 產生" : g.config_source === "models/" ? " · Hub 上沒有 config，用 models/ 裡的快照產生" : ""}
    {/if}
  </p>

  {#if g}
    <!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_static_element_interactions -->
    <div class="cw">
    <div class="canvas" class:busy bind:this={canvasEl} onclick={click} onkeydown={keydown} use:pan>
      {#if result?.error}<p class="note">{result.error}</p>
      {:else if result}
        <svg class="trace-svg" viewBox="0 0 {result.W} {result.H}" width={result.W * zoom} height={result.H * zoom}>{@html result.svg}</svg>
      {:else}<p class="note">排版中…</p>{/if}
    </div>
    </div>
  {/if}
</div>

<style>
  .tv{display:flex;flex-direction:column;gap:8px}
  .note a{color:inherit}
  .tools{display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center;font-size:.85rem;color:var(--muted)}
  .spacer{flex:1}
  .tools .btn{padding:4px 10px;font-size:.82rem}
  .cw{position:relative;min-width:0}
  .canvas{background:var(--panel);border:1px solid var(--line);border-radius:var(--r-lg);overflow:auto;overscroll-behavior:contain;padding:12px;max-height:80vh;min-width:0}
  /* 手機、平板：畫布不限高、不攔截捲動，手指上下滑就是捲整頁（橫向太寬時仍可在畫布內左右滑） */
  @media (max-width:760px), (pointer:coarse){ .canvas{max-height:none;overscroll-behavior:auto} }
  .canvas.busy{opacity:.7}
  .trace-svg{display:block;margin:0 auto}
  .trace-svg :global(text){font-family:var(--font-mono);fill:var(--fg)}
  .trace-svg :global(.tn-l){font-size:12px;font-weight:500;font-family:var(--font-body)}
  .trace-svg :global(.tn-s){font-size:10.5px;fill:var(--muted)}
  .trace-svg :global(.tn rect){fill:var(--panel);stroke:var(--edge);stroke-width:1}
  .trace-svg :global(.tn-mod){cursor:pointer}
  .trace-svg :global(.tn-mod rect){stroke-width:1.6}
  .trace-svg :global(.tn-mod:hover rect){filter:brightness(.96)}
  .trace-svg :global(.tn-mm rect){stroke:var(--emb)} .trace-svg :global(.tn-sm rect){stroke:var(--attn)}
  .trace-svg :global(.tn-sh rect){fill:var(--sh-bg);stroke:var(--sh)} .trace-svg :global(.tn-io rect){fill:var(--bg);stroke-dasharray:4 3}
  .trace-svg :global(.tn-emb rect){fill:var(--emb-bg);stroke:var(--emb)} .trace-svg :global(.tn-attn rect){fill:var(--attn-bg);stroke:var(--attn)}
  .trace-svg :global(.tn-mlp rect){fill:var(--mlp-bg);stroke:var(--mlp)} .trace-svg :global(.tn-norm rect){fill:var(--norm-bg);stroke:var(--norm)}
  .trace-svg :global(.tn-rope rect){fill:var(--rope-bg);stroke:var(--rope)} .trace-svg :global(.tn-layer rect){fill:var(--bg);stroke:var(--fg);stroke-dasharray:5 3}
  .trace-svg :global(.tc rect){fill:none;stroke:var(--line);stroke-width:1.3;stroke-dasharray:6 4}
  .trace-svg :global(.tc .tc-attn){stroke:var(--attn)} .trace-svg :global(.tc .tc-mlp){stroke:var(--mlp)}
  .trace-svg :global(.tc .tc-norm){stroke:var(--norm)} .trace-svg :global(.tc .tc-emb){stroke:var(--emb)}
  .trace-svg :global(.tc-l){font-size:11px;fill:var(--muted);cursor:pointer;font-family:var(--font-body);font-weight:500}
  .trace-svg :global(.tc-l:hover){fill:var(--fg);text-decoration:underline}
  .trace-svg :global(.te){fill:none;stroke:var(--edge);stroke-width:1.2}
  .trace-svg :global(.tah){fill:var(--edge)}
</style>
