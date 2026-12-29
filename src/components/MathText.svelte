<!-- 一段文字，裡面 $...$ / $$...$$ 的部分用 KaTeX 排成數學式（語法見 lib/math.js） -->
<script>
  import "katex/dist/katex.min.css";
  import { splitMath, tex } from "../lib/math.js";
  let { text = "" } = $props();
  const parts = $derived(splitMath(text));
</script>

{#each parts as p}{#if p.math != null}<span class="math" class:display={p.display}>{@html tex(p.math, p.display)}</span>{:else}{p.text}{/if}{/each}

<style>
  .math :global(.katex){font-size:1.15em}
  .math.display{display:block;margin:4px 0;overflow-x:auto;overflow-y:hidden}
</style>
