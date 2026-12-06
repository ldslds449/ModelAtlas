<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  const pick = new Set([2, 5]);
</script>
<Figure title="router 挑 expert" viewBox="0 0 320 124" caption="router 替 token 打分，只跑分數最高的 k 個 expert（這裡 8 選 2），輸出依分數加權相加">
  <rect class="b" x="134" y="4" width="52" height="20" rx="5" /><text x="160" y="18" text-anchor="middle">token</text>
  <path class="arr" d="M 160 24 V 34" /><rect class="b norm" x="124" y="34" width="72" height="20" rx="5" /><text x="160" y="48" text-anchor="middle">router</text>
  {#each Array(8) as _, i}
    {@const x = 12 + i * 38}
    <path class={pick.has(i) ? "arr" : "ln dash"} d="M 160 54 L {x + 16} 72" />
    <rect x={x} y="72" width="32" height="22" rx="4" class={pick.has(i) ? "b mlp" : "b off"} /><Tex x={x + 16} y={87} anchor="middle" muted={!pick.has(i)} tex={`E_${i}`} />
    {#if pick.has(i)}<path class="arr" d="M {x + 16} 94 L 160 106" />{/if}
  {/each}
  <Tex x={160} y={118} anchor="middle" tex={"y=\\sum_j p_j\\,E_j(x)"} />
</Figure>
