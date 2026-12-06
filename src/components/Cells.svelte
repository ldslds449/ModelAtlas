<!--
  一排（或多排）等寬的小方格，用 SVG 畫、座標用整數個實體像素，
  所以不管螢幕縮放比例是多少，每一格寬度和間距都完全一樣。
  items: [{ color: "attn", title?, mark?, solid?, level?, ring? }]，color 是 CSS 變數名稱
  level：格子高度等級（1 滿格、2 約六成、3 約三成，底部對齊）。沒給的話從 color 的後綴推：attn-2 → 2、attn-3 → 3。
    同色相的變體只靠深淺很難分，所以再加上高度：越矮 = 看的範圍越小或越便宜（和 app.css 的變體定義一致）。
  ring：空心格（淺底 + 粗框），用來標「另一種」的同色格子，例如 shared expert。
-->
<script module>
  /** 格子的高度等級：明確給的 level，否則看 color 後綴（attn-2 → 2） */
  export const levelOf = it => it.level || +(/-(\d)$/.exec(it.color)?.[1] || 1);
</script>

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
  const FRAC = { 1: 1, 2: 0.6, 3: 0.3 };
  const hOf = it => Math.max(dev(2), Math.round(h * (FRAC[levelOf(it)] || 1)));
  const sw = $derived(dev(1.5));
</script>

<svg width={W / d} height={H / d} viewBox="0 0 {W} {H}" role={label ? "img" : undefined} aria-label={label || undefined} aria-hidden={label ? undefined : "true"}>
  {#each items as it, i}
    {@const x = (i % nc) * (c + g)}
    {@const y = top + Math.floor(i / nc) * (h + g)}
    {@const hh = hOf(it)}
    {#if it.ring}
      <rect x={x + sw / 2} y={y + h - hh + sw / 2} width={c - sw} height={hh - sw} rx={r} style:fill="var(--{it.color}-bg)" style:stroke="var(--{it.color})" stroke-width={sw} class="solid">
        {#if it.title}<title>{it.title}</title>{/if}
      </rect>
    {:else}
    {#if hh < h}<rect {x} {y} width={c} height={h} rx={r} class="track" />{/if}
    <rect {x} y={y + h - hh} width={c} height={hh} rx={r} style:fill="var(--{it.color})" class:solid={it.solid}>
      {#if it.title}<title>{it.title}</title>{/if}
    </rect>
    {/if}
    {#if it.mark}<circle cx={x + c / 2} cy={dev(2.5)} r={dev(2.5)} style:fill="var(--fg)" />{/if}
  {/each}
</svg>

<style>
  svg{display:block;flex:none;overflow:visible}
  rect{opacity:.85}
  rect.track{fill:var(--line);opacity:.45;pointer-events:none}
  rect.solid{opacity:1}
  rect:hover{opacity:1;stroke:var(--fg);stroke-width:2px;paint-order:stroke}
</style>
