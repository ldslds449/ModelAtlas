<!--
  一排（或多排）等寬的小方格，用 SVG 畫、座標用整數個實體像素，
  所以不管螢幕縮放比例是多少，每一格寬度和間距都完全一樣。
  items: [{ color: "attn", title?, mark?, solid? }]，color 是 CSS 變數名稱
-->
<script>
  import { px, dev } from "../lib/pixel.svelte.js";

  let { items, cell = 8, gap = 2, height = cell, cols = 0, label = "" } = $props();
  const d = $derived(px.dpr);
  const c = $derived(dev(cell)), g = $derived(dev(gap)), h = $derived(dev(height));
  const nc = $derived(Math.max(1, Math.min(cols || items.length, items.length)));
  const nr = $derived(Math.ceil(items.length / nc));
  const hasMark = $derived(items.some(it => it.mark));
  const top = $derived(hasMark ? dev(7) : 0);
  const r = $derived(Math.min(dev(2), Math.floor(c / 3)));
  const W = $derived(nc * c + (nc - 1) * g);
  const H = $derived(top + nr * h + (nr - 1) * g);
</script>

<svg width={W / d} height={H / d} viewBox="0 0 {W} {H}" role={label ? "img" : undefined} aria-label={label || undefined} aria-hidden={label ? undefined : "true"}>
  {#each items as it, i}
    {@const x = (i % nc) * (c + g)}
    {@const y = top + Math.floor(i / nc) * (h + g)}
    <rect {x} {y} width={c} height={h} rx={r} style:fill="var(--{it.color})" class:solid={it.solid}>
      {#if it.title}<title>{it.title}</title>{/if}
    </rect>
    {#if it.mark}<circle cx={x + c / 2} cy={dev(2.5)} r={dev(2.5)} style:fill="var(--fg)" />{/if}
  {/each}
</svg>

<style>
  svg{display:block;flex:none;overflow:visible}
  rect{opacity:.85}
  rect.solid{opacity:1}
  rect:hover{opacity:1;stroke:var(--fg);stroke-width:2px;paint-order:stroke}
</style>
