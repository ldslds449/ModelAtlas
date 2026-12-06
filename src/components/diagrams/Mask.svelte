<script>
  import Figure from "./Figure.svelte";
  const N = 8, c = 11, W = 3;
</script>
<Figure title="看得到哪些 token" viewBox="0 0 320 120" caption="列是 query、行是 key；有顏色的格子代表看得到。左：causal，右：sliding window = 3">
  {#each [0, 1] as k}
    <text x={30 + k * 160 + N * c / 2} y="10" text-anchor="middle" class="m">{k ? "sliding window" : "causal"}</text>
    {#each Array(N) as _, i}{#each Array(N) as _, j}
      <rect x={30 + k * 160 + j * c} y={16 + i * c} width={c - 1.5} height={c - 1.5} rx="1.5"
        class={j <= i && (!k || i - j < W) ? "on" : "off"} opacity={j <= i && (!k || i - j < W) ? 0.75 : 1} />
    {/each}{/each}
  {/each}
</Figure>
