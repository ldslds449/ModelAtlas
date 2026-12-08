<!-- K-quant（Q4_K）：256 個權重一個 super-block，分 8 個 block，每個 block 的 scale / min 也量化成 6-bit -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  const X = 66, c = 6.5, Y0 = 40, rh = 11;
  // 示意用的 4-bit 值（0–15），越深越大
  const q = (r, i) => (r * 7 + i * 5 + (i >> 3) * 3) % 16;
</script>
<Figure title="一個 super-block 怎麼存（Q4_K）" viewBox="0 0 320 168" caption={"256 個權重分成 8 個 block，每個權重存 4-bit 整數 $q$。每個 block 有自己的 scale $s_j$ 和 min $m_j$，但它們也只用 6-bit 存，再由整個 super-block 共用的兩個 FP16 數字 $d$、$d_{\\min}$ 換算回來"}>
  <rect x="16" y="6" width="44" height="18" rx="3" class="b norm" /><Tex x={38} y={19} anchor="middle" tex={"d"} />
  <rect x="64" y="6" width="44" height="18" rx="3" class="b norm" /><Tex x={86} y={19} anchor="middle" tex={"d_{\\min}"} />
  <text x="114" y="19" class="m">FP16 × 2，整個 super-block 共用</text>
  <text x="16" y={Y0 - 4} class="m">6-bit</text><text x={X} y={Y0 - 4} class="m">32 個 4-bit 權重（越深值越大）</text>
  {#each Array(8) as _, r}
    {@const y = Y0 + r * rh}
    <rect x="16" {y} width="44" height={rh - 2} rx="2" class="b rope" />
    <text x="38" y={y + 7.5} text-anchor="middle" class="m">s{r + 1}, m{r + 1}</text>
    {#each Array(32) as _, i}
      <rect x={X + i * c} {y} width={c - 1} height={rh - 2} rx="1" fill="var(--mlp)" fill-opacity={0.12 + q(r, i) / 15 * 0.75} />
    {/each}
  {/each}
  <Tex x={160} y={Y0 + 8 * rh + 18} anchor="middle" tex={"w\\approx d\\,s_j\\,q-d_{\\min}\\,m_j"} />
  <Tex x={160} y={Y0 + 8 * rh + 38} anchor="middle" tex={"\\tfrac{2\\cdot16+8\\cdot(6+6)+256\\cdot4}{256}=4.5\\text{ bit / 權重}"} />
</Figure>
