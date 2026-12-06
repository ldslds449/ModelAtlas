<!-- 權重量化：連續的權重值四捨五入到少數幾個等級（每組一個 scale） -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  const w = [0.42, -0.31, 0.88, 0.05, -0.67, 0.23, -0.12, 0.71, -0.9, 0.36];
  const levels = 7, s = 0.9 / 3;          // 示意：3-bit 對稱，等級 −3 … 3
  const q = x => Math.max(-3, Math.min(3, Math.round(x / s))) * s;
  const Y = v => 58 - v * 40;
</script>
<Figure viewBox="0 0 320 120" caption={"原本的權重（灰）被四捨五入到少數幾個等級（色）；每組權重存一個 scale $s$，還原時 $w\\approx s\\cdot q$"}>
  {#each Array(levels) as _, i}<line x1="10" y1={Y((i - 3) * s)} x2="250" y2={Y((i - 3) * s)} class="ln dash" stroke-opacity=".35" />{/each}
  {#each w as x, i}
    {@const cx = 22 + i * 23}
    <rect x={cx - 7} y={Math.min(Y(x), 58)} width="6" height={Math.abs(x) * 40} fill="var(--edge)" fill-opacity=".5" />
    <rect x={cx} y={Math.min(Y(q(x)), 58)} width="6" height={Math.abs(q(x)) * 40} class="b mlp" />
  {/each}
  <Tex x={258} y={Y(3 * s) + 4} muted tex={"+3s"} /><Tex x={258} y={62} muted tex={"0"} /><Tex x={258} y={Y(-3 * s) + 4} muted tex={"-3s"} />
  <text x="130" y="116" text-anchor="middle" class="m">16-bit 的值 → 4-bit 只剩 16 個等級（圖是 7 個等級示意）</text>
</Figure>
