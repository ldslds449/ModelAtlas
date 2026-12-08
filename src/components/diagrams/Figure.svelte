<!-- 圖解外框：統一的 SVG 樣式（顏色都用主題 token，深色模式自動跟著變）。title 是圖上方的小標題（一個術語有多張圖時用）；caption 可以用 $...$ 寫 LaTeX；圖裡的數學標籤用 Tex.svelte。 -->
<script>
  import MathText from "../MathText.svelte";
  let { viewBox = "0 0 320 140", title = "", caption = "", label = "", tall = false, children } = $props();
</script>

<figure>
  {#if title}<div class="ttl">{title}</div>{/if}
  <svg {viewBox} class:tall role="img" aria-label={label || caption.replace(/\$/g, "")}>
    <defs><marker id="dga" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="var(--edge)" /></marker></defs>
    {@render children()}
  </svg>
  {#if caption}<figcaption><MathText text={caption} /></figcaption>{/if}
</figure>

<style>
  /* svg 是 overflow:visible（標籤可以稍微超出 viewBox），在 figure 的邊框裁掉，KaTeX 的 foreignObject 才不會把頁面撐寬 */
  figure{margin:0;background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:10px 10px 6px;overflow:clip;min-width:0}
  svg{display:block;width:100%;height:auto;max-height:220px;overflow:visible}
  /* 比較表的總覽圖有好幾排面板，不限制高度 */
  svg.tall{max-height:none}
  .ttl{font-size:var(--fs-label);font-weight:500;color:var(--fg);margin-bottom:6px}
  figcaption{font-size:var(--fs-meta);color:var(--muted);margin-top:4px;text-align:center}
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
