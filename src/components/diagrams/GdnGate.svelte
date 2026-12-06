<!-- GDN 圖 4：gate α 讓舊記憶慢慢淡掉；α 由輸入決定，可以一次清空 -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  const N = 8;
  // 第 i 個 token 在第 N 步還剩多少：後面每一步的 α 相乘
  const keep = al => Array.from({ length: N }, (_, i) => al.slice(i + 1).reduce((p, a) => p * a, 1));
  const fixed = keep(Array(N).fill(.75));
  const alphas = Array(N).fill(.92); alphas[5] = .02;
  const data = keep(alphas);
</script>
<Figure viewBox="0 0 320 128" title="gate α：讓舊記憶淡掉"
  caption={"每讀一個 token，整個 $S$ 先乘上 $\\alpha$（0 到 1）。越早的 token 被乘越多次，留下的份量越少；$\\alpha$ 是從目前的輸入算出來的，模型可以自己決定什麼時候該忘"}>
  {#each [[fixed, 24, "每一步都是 α = 0.75：越早的越淡"], [data, 82, "α 由輸入決定：讀到第 6 個 token（換話題）時 α ≈ 0，前面一次清掉"]] as [w, y, label]}
    <text x="14" y={y - 8} class="m">{label}</text>
    {#each w as o, i}
      <rect x={14 + i * 34} y={y} width="28" height="22" rx="4" fill="var(--attn)" fill-opacity={.06 + o * .8} stroke="var(--attn)" stroke-opacity={.25 + o * .75} />
      <Tex x={28 + i * 34} y={y + 15} anchor="middle" tex={`t_{${i + 1}}`} />
    {/each}
    <text x={14 + (N - 1) * 34 + 14} y={y + 34} text-anchor="middle" class="m">現在</text>
  {/each}
  <Tex x={14 + 5 * 34 + 14} y={116} anchor="middle" muted tex={"\\alpha\\approx 0"} />
</Figure>
