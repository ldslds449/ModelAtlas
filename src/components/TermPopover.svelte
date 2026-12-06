<!-- 滑鼠移到 <Term> 上時出現的小卡（全站只有一個） -->
<script>
  import { app } from "../lib/app.svelte.js";
  import { TERM_BY_ID } from "../lib/glossary.js";
  import TermCard from "./TermCard.svelte";

  const term = $derived(app.hover ? TERM_BY_ID.get(app.hover.id) : null);
  let box = $state(), pos = $state({ left: 0, top: 0 });
  $effect(() => {
    if (!app.hover || !box) return;
    const r = app.hover.rect, w = box.offsetWidth, h = box.offsetHeight, vw = innerWidth, vh = innerHeight;
    const left = Math.max(8, Math.min(vw - w - 8, r.left + r.width / 2 - w / 2));
    const below = r.bottom + 8 + h < vh || r.top < h + 16;
    pos = { left, top: below ? r.bottom + 6 : r.top - h - 6 };
  });
  const keep = () => { if (app.hover) app.hover = { ...app.hover, pinned: true }; };
  const leave = () => { app.hover = null; };
</script>

<svelte:window onscroll={() => (app.hover = null)} onkeydown={e => e.key === "Escape" && (app.hover = null)} />

{#if term}
  <div class="pop" bind:this={box} role="tooltip" style:left="{pos.left}px" style:top="{pos.top}px"
    onmouseenter={keep} onmouseleave={leave}>
    <TermCard {term} variant="brief" headingLevel={3} />
  </div>
{/if}

<style>
  .pop{position:fixed;z-index:40;width:min(340px,calc(100vw - 16px));background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:10px 12px;box-shadow:0 6px 24px #0002}
</style>
