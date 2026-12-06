<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  const xs = [30, 60, 90, 120];
</script>
<Figure viewBox="0 0 320 130" caption={"4 條 residual stream：讀的時候各自 norm、乘上逐元素 gate $G$ 再平均；寫的時候每條用自己的倍率 $s_i$ 加上 block 輸出"}>
  {#each xs as x, i}<line x1={x} y1="6" x2={x} y2="124" stroke="var(--emb)" stroke-width="2" stroke-opacity=".7" /><Tex x={x} y={4} anchor="middle" muted tex={`R_${i + 1}`} />
    <path class="ln" d="M {x} 30 C {x} 40 160 34 166 42" stroke-opacity=".7" />
    <path class="arr" d="M 236 92 C 230 100 {x + 20} 98 {x + 3} 104" />
  {/each}
  <rect class="b norm" x="138" y="42" width="140" height="24" rx="5" /><Tex x={208} y={58} anchor="middle" tex={"\\text{Norm}\\to G\\to\\text{mean}"} />
  <path class="arr" d="M 208 66 V 74" /><rect class="b attn" x="173" y="74" width="70" height="20" rx="5" /><text x="208" y="88" text-anchor="middle">Block</text>
  <Tex x={246} y={112} muted tex={"\\times s_i\\ \\text{寫回}"} />
</Figure>
