<!-- MXFP4：32 個 FP4（E2M1）共用一個 E8M0 scale -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  const VALS = [0, 0.5, 1, 1.5, 2, 3, 4, 6];
  const q = Array.from({ length: 32 }, (_, i) => VALS[(i * 5 + (i >> 2)) % 8] * (i % 3 === 1 ? -1 : 1));
  const X = 16, c = 16;
</script>
<Figure title="一個區塊怎麼存" viewBox="0 0 320 124" caption="每 32 個權重一組，每個只存 4-bit 的 E2M1 值（±0、0.5、1、1.5、2、3、4、6），整組共用一個 8-bit 的 scale（2 的次方）。還原時 $\hat w_i=q_i\cdot 2^e$">
  <text x={X} y="12" class="m">32 個 FP4 值（橘正、藍負，越深絕對值越大）</text>
  {#each q as v, i}
    {@const x = X + (i % 16) * c}
    {@const y = 18 + (i >> 4) * 18}
    <rect {x} {y} width={c - 2} height="16" rx="2" fill={v < 0 ? "var(--emb)" : "var(--mlp)"} fill-opacity={0.15 + Math.abs(v) / 6 * 0.8} />
  {/each}
  <rect x="276" y="18" width="36" height="34" rx="4" class="b norm" /><Tex x={294} y={40} anchor="middle" tex={"2^{e}"} />
  <text x="294" y="64" text-anchor="middle" class="m">E8M0</text>
  <rect x={X} y="76" width="256" height="12" rx="2" class="b mlp" /><rect x={X + 258} y="76" width="16" height="12" rx="2" class="b norm" />
  <text x={X + 128} y="85" text-anchor="middle" class="m">32 × 4 = 128 bit</text><text x={X + 280} y="86" class="m">+8</text>
  <Tex x={160} y={110} anchor="middle" tex={"136\\text{ bit}\\div 32=4.25\\text{ bit / 權重}"} />
</Figure>
