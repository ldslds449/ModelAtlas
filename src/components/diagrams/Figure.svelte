<!-- 圖解外框：統一的 SVG 樣式（顏色都用主題 token，深色模式自動跟著變）。 -->
<script>
  let { viewBox = "0 0 320 140", caption = "", label = "", children } = $props();
</script>

<figure>
  <svg {viewBox} role="img" aria-label={label || caption}>
    <defs><marker id="dga" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="var(--edge)" /></marker></defs>
    {@render children()}
  </svg>
  {#if caption}<figcaption>{caption}</figcaption>{/if}
</figure>

<style>
  figure{margin:0;background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:10px 10px 6px}
  svg{display:block;width:100%;height:auto;max-height:220px;overflow:visible}
  figcaption{font-size:.72rem;color:var(--muted);margin-top:4px;text-align:center}
  svg :global(text){font-family:var(--font-body);font-size:10px;fill:var(--fg)}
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
