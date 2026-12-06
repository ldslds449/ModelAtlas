<!-- 依名稱選擇圖解（glossary.js 的 diagram 欄位） -->
<script>
  import Attention from "./Attention.svelte";
  import Gqa from "./Gqa.svelte";
  import KvCache from "./KvCache.svelte";
  import Mask from "./Mask.svelte";
  import Delta from "./Delta.svelte";
  import Qsa from "./Qsa.svelte";
  import Rope from "./Rope.svelte";
  import Mrope from "./Mrope.svelte";
  import Glu from "./Glu.svelte";
  import Moe from "./Moe.svelte";
  import PrePost from "./PrePost.svelte";
  import Gr from "./Gr.svelte";
  import Ngram from "./Ngram.svelte";
  import Patch from "./Patch.svelte";
  const MAP = { attention: Attention, gqa: Gqa, kvcache: KvCache, mask: Mask, delta: Delta, qsa: Qsa, rope: Rope, mrope: Mrope,
    glu: Glu, moe: Moe, prepost: PrePost, gr: Gr, ngram: Ngram, patch: Patch };
  let { name } = $props();
  const C = $derived(MAP[name]);
</script>

{#if C}<C />{/if}
