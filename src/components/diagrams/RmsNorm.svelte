<!-- RMSNorm：向量除以 RMS，再乘 γ -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  const v = [3.2, -2.4, 4.0, 1.6, -3.6, 2.8];
  const rms = Math.sqrt(v.reduce((a, x) => a + x * x, 0) / v.length);
  const bar = (vals, x0, s) => vals.map((x, i) => ({ x: x0 + i * 14, y: x > 0 ? 56 - x * s : 56, h: Math.abs(x) * s }));
</script>
<Figure viewBox="0 0 320 112" caption={"把整個向量除以它的大小（RMS），數值回到差不多 ±1；再乘上學到的 $\\gamma$ 調整每一維"}>
  <line x1="10" y1="56" x2="100" y2="56" class="ln" stroke-opacity=".5" /><line x1="210" y1="56" x2="300" y2="56" class="ln" stroke-opacity=".5" />
  {#each bar(v, 14, 10) as b}<rect x={b.x} y={b.y} width="10" height={b.h} class="b attn" />{/each}
  {#each bar(v.map(x => x / rms), 214, 10) as b}<rect x={b.x} y={b.y} width="10" height={b.h} class="b norm" />{/each}
  <path class="arr" d="M 112 56 H 198" />
  <Tex x={155} y={46} anchor="middle" tex={"\\div\\,\\mathrm{RMS}(x)"} /><Tex x={155} y={76} anchor="middle" muted tex={"\\times\\,\\gamma"} />
  <text x="55" y="108" text-anchor="middle" class="m">之前：大小不一</text><text x="255" y="108" text-anchor="middle" class="m">之後：大小一致</text>
</Figure>
