<!-- CSA / HCA：舊 KV 沿序列合併，近期 KV 保留原樣 -->
<script>
  import Figure from "./Figure.svelte";
  const X = 64, c = 8, OLD = 24, REC = 8;
  const pick = new Set([1, 4]);
  const rows = [["原始 KV", 14], ["CSA 4:1", 50], ["HCA", 86]];
</script>
<Figure title="舊的 KV 壓成區塊" viewBox="0 0 320 132" caption="CSA 把舊 token 每 4 個併成 1 項，索引器再替每個 query 挑出最相關的幾項（橘色）；HCA 併得更粗（每 128 個 1 項，圖上縮小示意），全部都讀。最近的 token 一律保留原樣">
  {#each rows as [lab, y], r}
    <text x="4" y={y + 11} class="m">{lab}</text>
    {#if r === 0}
      {#each Array(OLD) as _, i}<rect x={X + i * c} {y} width={c - 2} height="14" rx="1.5" class="b emb" />{/each}
    {:else if r === 1}
      {#each Array(OLD / 4) as _, b}<rect x={X + b * 4 * c} {y} width={4 * c - 2} height="14" rx="3" class={pick.has(b) ? "b mlp" : "b off"} />{/each}
    {:else}
      <rect x={X} {y} width={OLD * c - 2} height="14" rx="3" class="b emb" stroke-width="1.6" />
    {/if}
    {#each Array(REC) as _, i}<rect x={X + (OLD + i) * c + 4} {y} width={c - 2} height="14" rx="1.5" class="b attn" />{/each}
  {/each}
  {#each Array(OLD / 4) as _, b}<path class="ln" stroke-opacity=".35" d="M {X + b * 4 * c + 15} 28 V 50" />{/each}
  <text x={X + OLD * c / 2} y="116" text-anchor="middle" class="m">較早的 token</text>
  <text x={X + (OLD + REC / 2) * c + 4} y="116" text-anchor="middle" class="m">近期視窗</text>
</Figure>
