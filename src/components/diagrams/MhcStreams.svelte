<!-- mHC：多條 residual stream；混合矩陣列欄和為 1；讀成一個向量給 F，再寫回各條 -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  const M = [[.7, .1, .1, .1], [.1, .6, .2, .1], [.1, .2, .6, .1], [.1, .1, .1, .7]];
  const X = 34, Y = 22, c = 22;
  const sy = i => 70 + i * 13;
</script>
<Figure title="stream 之間怎麼混合" viewBox="0 0 320 136" caption={"左：4 條 stream 之間的混合矩陣 $H_{res}$ 經 Sinkhorn 正規化，每列、每欄加起來都是 1，訊號不會一層層放大。右：4 條 stream 加權讀成一個向量給 attention 或 FFN（$F$），結果再按權重寫回各條"}>
  <Tex x={X + 2 * c} y={14} anchor="middle" muted tex={"H_{res}"} />
  {#each M as row, i}{#each row as v, j}
    <rect x={X + j * c} y={Y + i * c} width={c - 2} height={c - 2} rx="2" fill="var(--norm)" fill-opacity={0.1 + v * 0.8} />
    <text x={X + j * c + 10} y={Y + i * c + 14} text-anchor="middle" class="m" style:fill={v > .5 ? "var(--panel)" : undefined}>{v}</text>
  {/each}<text x={X + 4 * c + 2} y={Y + i * c + 14} class="m">= 1</text>{/each}
  <text x={X + 2 * c} y={Y + 4 * c + 12} text-anchor="middle" class="m">每欄也 = 1</text>
  {#each Array(4) as _, i}<line x1="168" y1={sy(i)} x2="310" y2={sy(i)} stroke="var(--emb)" stroke-width="2" stroke-opacity=".6" />{/each}
  {#each Array(4) as _, i}<path class="ln" stroke="var(--norm)" stroke-opacity=".8" d="M {184 + i * 6} {sy(i)} L 214 46" /><circle cx={184 + i * 6} cy={sy(i)} r="2" fill="var(--norm)" />{/each}
  <rect x="206" y="20" width="46" height="26" rx="5" class="b attn" /><Tex x={229} y={38} anchor="middle" tex="F" />
  {#each Array(4) as _, i}<path class="arr" stroke="var(--norm)" stroke-opacity=".8" d="M 244 46 L {296 - i * 8} {sy(i) - 2}" />{/each}
  <Tex x={200} y={40} anchor="end" muted tex={"H_{pre}"} /><Tex x={258} y={36} muted tex={"H_{post}"} />
  <text x="240" y="130" text-anchor="middle" class="m">4 條 residual stream</text>
</Figure>
