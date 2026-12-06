<!-- MoE 負載平衡：每個 expert 分到多少 token -->
<script>
  import Figure from "./Figure.svelte";
  const sets = [["沒有 load-balancing", [38, 30, 6, 4, 8, 2, 7, 5]], ["有 load-balancing loss", [13, 12, 12, 13, 12, 13, 12, 13]]];
  const B = 84, k = 1.7;
</script>
<Figure title="為什麼要平衡負載" viewBox="0 0 320 114" caption="每個 expert 分到的 token 數（共 100 個，8 個 expert）。不加限制時 router 容易一直選少數幾個，其他 expert 學不到東西，平行運算也被最忙的那個拖慢；訓練時加 load-balancing loss 讓分配接近平均（虛線）">
  {#each sets as [lab, v], g}
    {@const x0 = 18 + g * 160}
    <line x1={x0 - 4} y1={B - 12.5 * k} x2={x0 + 132} y2={B - 12.5 * k} class="ln dash" stroke-opacity=".6" />
    {#each v as n, i}
      <rect x={x0 + i * 16} y={B - n * k} width="12" height={n * k} rx="2" class="b mlp" />
      <text x={x0 + i * 16 + 6} y={B + 10} text-anchor="middle" class="m">{i}</text>
    {/each}
    <text x={x0 + 62} y="108" text-anchor="middle" class="m">{lab}</text>
  {/each}
</Figure>
