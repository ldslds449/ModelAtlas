<!-- 文字裡的術語。滑鼠移過去（或鍵盤 focus）顯示 popover，點擊打開 drawer。 -->
<script>
  import { app, openTerm } from "../lib/app.svelte.js";
  let { id, children } = $props();
  let el, timer;
  function show(){
    clearTimeout(timer);
    timer = setTimeout(() => { if (el) app.hover = { id, rect: el.getBoundingClientRect() }; }, 220);
  }
  function hide(){
    clearTimeout(timer);
    // 留一點時間讓滑鼠移進 popover
    timer = setTimeout(() => { if (app.hover?.id === id && !app.hover.pinned) app.hover = null; }, 180);
  }
</script>

<button bind:this={el} type="button" class="term" aria-haspopup="dialog"
  onmouseenter={show} onmouseleave={hide} onfocus={show} onblur={hide}
  onclick={() => { clearTimeout(timer); openTerm(id); }}>{@render children()}</button>

<style>
  .term{all:unset;cursor:help;border-bottom:1px dotted color-mix(in srgb,var(--accent) 70%,transparent);color:inherit;font:inherit;line-height:inherit}
  .term:hover,.term:focus-visible{color:var(--accent);border-bottom-style:solid}
  /* 觸控：字不變大，只把可以點的範圍往上下延伸 */
  @media (pointer:coarse){ .term{position:relative} .term::after{content:"";position:absolute;inset:-10px -4px} }
  .term:focus-visible{outline:2px solid var(--accent);outline-offset:1px;border-radius:var(--r-xs)}
</style>
