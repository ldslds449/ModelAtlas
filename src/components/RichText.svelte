<!--
  一段文字：裡面出現的術語會變成 <Term>（滑鼠移過去看說明、點擊打開側邊說明）。
  傳 text 時自己切；多段文字要共用「只標第一次」時，由上層用 splitMany() 切好傳 parts。
-->
<script>
  import { splitTerms } from "../lib/pages.svelte.js";
  import Term from "./Term.svelte";
  let { text = "", parts = undefined } = $props();
  const ps = $derived(parts ?? splitTerms(String(text ?? "")));
</script>

{#each ps as p}{#if p.term}<Term id={p.term}>{p.text}</Term>{:else}{p.text}{/if}{/each}
