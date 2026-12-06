<!-- Muon：更新矩陣正交化，各方向（奇異值）的幅度拉平 -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  const sv = [1, 0.55, 0.22, 0.09, 0.04, 0.02];
</script>
<Figure viewBox="0 0 320 112" caption={"更新的各個方向（奇異值）原本差很多，只往少數方向走；Newton–Schulz 正交化後每個方向的幅度都接近 1"}>
  {#each sv as v, i}<rect x={20 + i * 16} y={84 - v * 64} width="12" height={v * 64} class="b attn" />{/each}
  {#each sv as _, i}<rect x={210 + i * 16} y={84 - 0.92 * 64} width="12" height={0.92 * 64} class="b norm" />{/each}
  <text x="64" y="100" text-anchor="middle" class="m">動量 M 的奇異值</text><text x="254" y="100" text-anchor="middle" class="m">正交化之後</text>
  <path class="arr" d="M 124 54 H 196" /><Tex x={160} y={46} anchor="middle" tex={"\\mathrm{NS}(M)"} /><text x="160" y="72" text-anchor="middle" class="m">Newton–Schulz</text>
</Figure>
