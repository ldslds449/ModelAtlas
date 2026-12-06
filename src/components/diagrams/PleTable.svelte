<!-- Per-Layer Embeddings：查表的一列切成每層一段，第 j 段只給第 j 層 -->
<script>
  import Figure from "./Figure.svelte";
  const L = 6, X = 72, s = 38, w = 34;
  const rows = [["token 3", 14, false], ["token 17", 32, false], ["⋮", 50, null], ["token 42", 66, true]];
</script>
<Figure title="每一層拿自己那一段" viewBox="0 0 320 134" caption="查表的每一列是一個 token，切成每層一小段。token 42 進來時，第 $j$ 段只送給第 $j$ 層，由該層用自己的 hidden 算 gate 決定加多少進 residual">
  {#each Array(L) as _, j}<text x={X + j * s + w / 2} y="9" text-anchor="middle" class="m">第 {j + 1} 層</text>{/each}
  {#each rows as [lab, y, hl]}
    <text x={X - 6} y={y + 11} text-anchor="end" class={hl ? "" : "m"}>{lab}</text>
    {#if hl !== null}
      {#each Array(L) as _, j}<rect x={X + j * s} {y} width={w} height="14" rx="2" class={hl ? "b emb" : "b off"} stroke-width={hl ? 1.6 : 1} />{/each}
    {/if}
  {/each}
  {#each Array(L) as _, j}
    {@const x = X + j * s + w / 2}
    <path class="arr" d="M {x} 80 V 98" />
    <rect x={X + j * s} y="98" width={w} height="22" rx="4" class="b attn" /><text {x} y="113" text-anchor="middle">+</text>
  {/each}
  <text x={X - 6} y="113" text-anchor="end" class="m">decoder</text>
</Figure>
