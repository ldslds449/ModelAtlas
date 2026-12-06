<script>
  import Figure from "./Figure.svelte";
  const score = [0.3, 0.9, 0.2, 0.75, 0.4];
  const top = new Set([1, 3]);
</script>
<Figure viewBox="0 0 320 120" caption="indexer 把 key 每 4 個壓成一個 block 打分，選分數最高的 block（這裡 2 個）加上最後未滿的 block，core attention 只看這些 token">
  <text x="4" y="34" class="m">分數</text>
  {#each Array(22) as _, i}
    {@const b = Math.floor(i / 4)}
    {@const x = 34 + i * 12.5}
    <rect x={x} y="78" width="10" height="16" rx="2" class={b === 5 || top.has(b) ? "on" : "off"} opacity={b === 5 || top.has(b) ? 0.8 : 1} />
  {/each}
  {#each score as s, b}
    {@const x = 34 + b * 50}
    <rect x={x} y={64 - s * 44} width="47" height={s * 44} rx="2" class={top.has(b) ? "b attn" : "b off"} />
    <path class="ln" d="M {x} 72 h 47" />
  {/each}
  <text x="290" y="60" text-anchor="middle" class="m">尾端</text>
  <text x="34" y="110" class="m">token →（選中的 token 有顏色）</text>
</Figure>
