<!-- 頁面還在下載時的畫面；下載失敗時請使用者重新整理。data-page-loading 給 scrollMemory.js 判斷 -->
<script>
  import { pages } from "../lib/pages.svelte.js";
  import Callout from "./Callout.svelte";
  /** @type {{name: string}} */
  let { name } = $props();
</script>

{#if pages.failed[name]}
  {#snippet acts()}<button class="btn sm" type="button" onclick={() => location.reload()}>重新整理</button>{/snippet}
  <Callout kind="err" title="這一頁讀取失敗" actions={acts}>可能是網路斷線，或網站剛更新。重新整理後會再讀一次。</Callout>
{:else}
  <p class="ld" role="status" data-page-loading>載入中…</p>
{/if}

<style>
  /* 很快就載入完時不要閃一下文字 */
  .ld{margin:0;padding:48px 0;min-height:60vh;text-align:center;color:var(--muted);animation:show 0s .2s both}
  @keyframes show{from{visibility:hidden}to{visibility:visible}}
</style>
