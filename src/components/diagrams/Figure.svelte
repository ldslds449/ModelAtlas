<!-- 圖解外框：統一的 SVG 樣式（顏色都用主題 token，深色模式自動跟著變）。title 是圖上方的小標題（一個術語有多張圖時用）；caption 可以用 $...$ 寫 LaTeX；圖裡的數學標籤用 Tex.svelte。點圖會在對話框裡放大。 -->
<script>
  import MathText from "../MathText.svelte";
  let { viewBox = "0 0 320 140", title = "", caption = "", label = "", tall = false, children } = $props();
  const aria = $derived(label || caption.replace(/\$/g, ""));
  let dlg = $state(), open = $state(false);
  function show() { open = true; queueMicrotask(() => dlg?.showModal()); }
  // 點對話框外面（backdrop）就關閉；Esc 只關這個對話框，不往上傳（不然術語抽屜也會跟著關）
  function backdrop(e) { if (e.target === dlg) dlg.close(); }
</script>

{#snippet icon()}<span class="zi" aria-hidden="true"><svg viewBox="0 0 16 16"><circle cx="7" cy="7" r="4.5" /><path d="M10.4 10.4 14 14M7 5v4M5 7h4" /></svg></span>{/snippet}

{#snippet art()}
  <defs><marker id="dga" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="var(--edge)" /></marker></defs>
  {@render children()}
{/snippet}

<figure>
  {#if title}<div class="head"><div class="ttl">{title}</div><button type="button" class="zb" tabindex="-1" aria-hidden="true" onclick={show}>{@render icon()}</button></div>{/if}
  <button type="button" class="zoom" class:solo={!title} onclick={show} aria-label={"放大圖解" + (title ? "：" + title : "")} title="點一下放大">
    <svg {viewBox} class:tall role="img" aria-label={aria}>{@render art()}</svg>
    {#if !title}{@render icon()}{/if}
  </button>
  {#if caption}<figcaption><MathText text={caption} /></figcaption>{/if}
</figure>

{#if open}
  <dialog bind:this={dlg} class="big" aria-label={title || aria} onclick={backdrop} onkeydown={e => e.key === "Escape" && e.stopPropagation()} onclose={() => (open = false)}>
    <div class="bhead">
      {#if title}<div class="ttl">{title}</div>{/if}
      <button type="button" class="btn sm close" onclick={() => dlg.close()}>關閉</button>
    </div>
    <svg {viewBox} role="img" aria-label={aria}>{@render art()}</svg>
    {#if caption}<p class="bcap"><MathText text={caption} /></p>{/if}
  </dialog>
{/if}

<style>
  /* svg 是 overflow:visible（標籤可以稍微超出 viewBox），在 figure 的邊框裁掉，KaTeX 的 foreignObject 才不會把頁面撐寬 */
  figure{margin:0;background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:10px 10px 6px;overflow:clip;min-width:0}
  .zoom{all:unset;display:block;position:relative;width:100%;cursor:zoom-in;border-radius:4px}
  .zoom:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
  /* 放大圖示：有標題時放在標題列右邊；沒有標題時疊在圖的右上角，滑過或聚焦才出現，不擋住圖 */
  .head{display:flex;align-items:flex-start;gap:8px;margin-bottom:6px}
  .head .ttl{margin:0;flex:1;min-width:0}
  .zb{all:unset;flex:none;cursor:zoom-in}
  .zi{flex:none;width:22px;height:22px;display:grid;place-items:center;border-radius:4px;background:var(--panel);border:1px solid var(--line);opacity:.6;transition:opacity .12s}
  figure:hover .zi{opacity:1}
  .solo .zi{position:absolute;top:0;right:0;opacity:0}
  .solo:hover .zi,.solo:focus-visible .zi{opacity:1}
  .zi svg{width:14px;height:14px;fill:none;stroke:var(--muted);stroke-width:1.5;stroke-linecap:round}
  figure > .zoom > svg{display:block;width:100%;height:auto;max-height:220px;overflow:visible}
  /* 比較表的總覽圖有好幾排面板，不限制高度 */
  figure > .zoom > svg.tall{max-height:none}
  .ttl{font-size:var(--fs-label);font-weight:500;color:var(--fg);margin-bottom:6px}
  figcaption{font-size:var(--fs-meta);color:var(--muted);margin-top:4px;text-align:center}

  .big{width:min(94vw,1100px);max-width:none;max-height:94vh;box-sizing:border-box;padding:14px 18px 12px;border:1px solid var(--line);border-radius:10px;background:var(--bg);color:var(--fg);overflow:auto}
  .big::backdrop{background:rgb(0 0 0 / .55)}
  .bhead{display:flex;align-items:center;gap:12px;margin-bottom:8px}
  .bhead .ttl{font-size:var(--fs-body);margin:0}
  .close{margin-left:auto}
  .big > svg{display:block;width:100%;height:auto;max-height:calc(94vh - 140px);overflow:visible}
  .bcap{margin:8px auto 0;max-width:70ch;font-size:var(--fs-ui);line-height:1.6;color:var(--muted);text-align:center}

  /* 圖內文字跟著 viewBox 縮放；主要文字用 meta 字級，次要註記小一號（9 個單位），圖都是照這兩個大小手動排的 */
  svg :global(text){font-family:var(--font-body);font-size:var(--fs-meta);fill:var(--fg)}
  svg :global(.m){fill:var(--muted);font-size:9px}
  svg :global(.mono){font-family:var(--font-mono)}
  svg :global(.b){fill:var(--panel);stroke:var(--edge);stroke-width:1}
  svg :global(.ln){stroke:var(--edge);stroke-width:1.2;fill:none}
  svg :global(.arr){stroke:var(--edge);stroke-width:1.2;fill:none;marker-end:url(#dga)}
  svg :global(.dash){stroke-dasharray:3 3}
  svg :global(.attn){fill:var(--attn-bg);stroke:var(--attn)}
  svg :global(.mlp){fill:var(--mlp-bg);stroke:var(--mlp)}
  svg :global(.norm){fill:var(--norm-bg);stroke:var(--norm)}
  svg :global(.emb){fill:var(--emb-bg);stroke:var(--emb)}
  svg :global(.rope){fill:var(--rope-bg);stroke:var(--rope)}
  svg :global(.off){fill:var(--bg);stroke:var(--line)}
  svg :global(.on){fill:var(--accent);stroke:var(--accent)}
</style>
