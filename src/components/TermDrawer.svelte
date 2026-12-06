<!-- 側邊抽屜：點術語後打開，內容和術語總覽共用 TermCard -->
<script>
  import { app } from "../lib/app.svelte.js";
  import { TERM_BY_ID } from "../lib/glossary.js";
  import TermCard from "./TermCard.svelte";

  const term = $derived(app.drawer ? TERM_BY_ID.get(app.drawer) : null);
  let panel = $state();
  $effect(() => { if (term && panel) { panel.scrollTop = 0; panel.focus(); } });
  const close = () => (app.drawer = null);
</script>

<svelte:window onkeydown={e => { if (e.key === "Escape" && app.drawer) close(); }} />

{#if term}
  <div class="scrim" onclick={close} aria-hidden="true"></div>
  <div class="drawer" bind:this={panel} tabindex="-1" role="dialog" aria-modal="true" aria-label={term.name}>
    <div class="bar">
      <button class="btn sm" type="button" onclick={() => { app.drawer = null; app.overview = true; }}>術語總覽</button>
      <button class="btn ghost sm" type="button" onclick={close} aria-label="關閉">✕</button>
    </div>
    <TermCard {term} variant="full" headingLevel={2} />
  </div>
{/if}

<style>
  .scrim{position:fixed;inset:0;background:#0003;z-index:50}
  .drawer{position:fixed;z-index:51;top:0;right:0;bottom:0;width:min(460px,100vw);background:var(--panel);border-left:1px solid var(--line);
    box-shadow:-8px 0 30px #0002;overflow:auto;overscroll-behavior:contain;padding:12px 18px 28px;display:flex;flex-direction:column;gap:10px;outline:none;animation:slide .18s ease-out}
  .bar{display:flex;justify-content:space-between;align-items:center;position:sticky;top:-12px;background:var(--panel);padding:6px 0;margin-top:-6px;z-index:1}
  @keyframes slide{from{transform:translateX(24px);opacity:.4}}
</style>
