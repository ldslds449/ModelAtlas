<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  const th = 0.5;
</script>
<Figure viewBox="0 0 320 130" caption={"同一個向量在位置 $m$ 旋轉 $m\\theta$。$q$ 和 $k$ 的內積只和它們的角度差（位置差）有關"}>
  <circle cx="90" cy="66" r="50" class="ln dash" />
  {#each [0, 1, 2, 3] as m}
    {@const a = -m * th}
    {@const x = 90 + 50 * Math.cos(a)}
    {@const y = 66 + 50 * Math.sin(a)}
    <line x1="90" y1="66" x2={x} y2={y} stroke="var(--rope)" stroke-width="1.6" stroke-opacity={0.4 + m * 0.2} marker-end="url(#dga)" />
    <Tex x={x + (m ? 4 : 6)} y={y + (m ? -2 : 4)} muted tex={`m=${m}`} />
  {/each}
  <Tex x={180} y={40} tex={"\\text{頻率 }\\theta_i=\\text{base}^{-2i/d}"} />
  {#each [0, 1, 2, 3, 4, 5] as i}<rect x={180 + i * 20} y="54" width="16" height={10 + i * 8} rx="2" class="b rope" opacity={1 - i * 0.12} />{/each}
  <text x="180" y="122" class="m">前面的維度轉得快 → 後面轉得慢</text>
</Figure>
