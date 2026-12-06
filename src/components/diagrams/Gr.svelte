<script>
  import Figure from "./Figure.svelte";
  const xs = [30, 60, 90, 120];
</script>
<Figure viewBox="0 0 320 130" caption="4 條 residual stream：讀的時候各自 norm、乘上逐元素 gate 再平均；寫的時候每條用自己的倍率 sᵢ 加上 block 輸出">
  {#each xs as x, i}<line x1={x} y1="6" x2={x} y2="124" stroke="var(--emb)" stroke-width="2" stroke-opacity=".7" /><text x={x} y="4" text-anchor="middle" class="m">R{"₁₂₃₄"[i]}</text>
    <path class="ln" d="M {x} 30 C {x} 40 170 34 176 44" stroke-opacity=".7" />
    <path class="arr" d="M 236 92 C 230 100 {x + 20} 98 {x + 3} 104" />
  {/each}
  <rect class="b norm" x="150" y="44" width="110" height="20" rx="5" /><text x="205" y="58" text-anchor="middle">Norm → gate G → mean</text>
  <path class="arr" d="M 205 64 V 72" /><rect class="b attn" x="170" y="72" width="70" height="20" rx="5" /><text x="205" y="86" text-anchor="middle">Block</text>
  <text x="246" y="112" class="m">× sᵢ 寫回</text>
</Figure>
