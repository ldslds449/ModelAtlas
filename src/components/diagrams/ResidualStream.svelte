<!-- residual stream：一條直通的主幹，每個 block 讀一份、算完加回去 -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  const blocks = [["Attn", "attn"], ["FFN", "mlp"], ["Attn", "attn"], ["FFN", "mlp"]];
  const Y = 78, cx = i => 70 + i * 62;
</script>
<Figure title="Residual stream" viewBox="0 0 320 112" caption="主幹是一條直通的加法路徑。每個 block 從主幹讀一份（先過 norm）、算完把結果加回去，所以 block 只要學「要改多少」；梯度也能沿著主幹直接回到前面的層">
  <line x1="24" y1={Y} x2="304" y2={Y} stroke="var(--emb)" stroke-width="3" stroke-opacity=".7" />
  <Tex x={18} y={Y + 4} anchor="end" tex={"h_0"} /><path class="arr" d="M 300 {Y} H 306" /><Tex x={310} y={Y + 4} tex={"h"} />
  {#each blocks as [lab, cls], i}
    {@const x = cx(i)}
    <path class="arr" d="M {x - 16} {Y} V 64 H {x - 16} V 46" />
    <rect x={x - 12 - 18} y="52" width="26" height="12" rx="3" class="b norm" /><text x={x - 17} y="61" text-anchor="middle" class="m">norm</text>
    <rect x={x - 22} y="18" width="44" height="26" rx="5" class="b {cls}" /><text x={x} y="35" text-anchor="middle">{lab}</text>
    <path class="arr" d="M {x + 16} 44 V {Y - 9}" />
    <circle cx={x + 16} cy={Y} r="8" class="b" /><text x={x + 16} y={Y + 4} text-anchor="middle">+</text>
  {/each}
  <text x="164" y="104" text-anchor="middle" class="m">residual stream（每一層共用的工作記憶）</text>
</Figure>
