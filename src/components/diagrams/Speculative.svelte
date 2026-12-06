<!-- 每張圖描繪一輪草稿與驗證。多欄表示同一步的分支。 -->
<script>
  import Figure from "./Figure.svelte";
  import { speculativeGraphs } from "../../lib/speculativeGraphs.js";

  let { name } = $props();
  const graph = $derived(speculativeGraphs[name]);
  const rowHeight = 34, boxHeight = 23, width = 340;
</script>

<Figure viewBox="0 0 {width} {graph.rows.length * rowHeight - 5}" title={graph.title} caption={graph.caption}
  label={graph.title + "。 " + graph.rows.map(row => row.join("、")).join(" → ")}>
  {#each graph.rows as row, i}
    {#if i > 0}
      {@const prev = graph.rows[i - 1]}
      {@const links = graph.links?.[i - 1] ?? (row.length === 2 && prev.length === 2
        ? [[0, 0], [1, 1]] : prev.length === 2 ? [[0, 0], [1, 0]] : row.length === 2 ? [[0, 0], [0, 1]] : [[0, 0]])}
      {#each links as [from, to]}
        <path class="arr" d="M {width * (from + 0.5) / prev.length} {(i - 1) * rowHeight + boxHeight + 3} L {width * (to + 0.5) / row.length} {i * rowHeight + 2}" />
      {/each}
    {/if}
    {#each row as node, j}
      {@const slot = width / row.length}
      <rect class="b" class:emb={i === 0} class:attn={i > 0 && i < graph.rows.length - 1}
        class:norm={i === graph.rows.length - 1} x={j * slot + 4} y={i * rowHeight + 3} width={slot - 8} height={boxHeight} rx="4" />
      <text x={(j + 0.5) * slot} y={i * rowHeight + 18} text-anchor="middle">{node}</text>
    {/each}
  {/each}
</Figure>
