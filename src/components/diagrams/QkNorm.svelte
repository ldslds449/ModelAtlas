<!-- QK-Norm：Q、K 長度不一 → RMSNorm 後長度一致，內積不會暴衝 -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  const before = [[34, -8], [70, -22], [52, 30]], R = 30;
  const unit = ([x, y]) => { const n = Math.hypot(x, y); return [x / n * R, y / n * R]; };
</script>
<Figure viewBox="0 0 320 120" caption={"Q、K 先各自 RMSNorm，長度拉回差不多一樣，$q\\cdot k$ 就不會因為向量越長而越大"}>
  {#each [0, 1] as k}
    {@const cx = k ? 228 : 60}
    <circle cx={cx} cy="62" r={R} class="ln dash" stroke-opacity=".5" />
    {#each before as v, i}
      {@const [dx, dy] = k ? unit(v) : v}
      <line x1={cx} y1="62" x2={cx + dx} y2={62 + dy} stroke={i === 2 ? "var(--rope)" : "var(--attn)"} stroke-width="1.8" marker-end="url(#dga)" />
    {/each}
    <text x={cx} y="114" text-anchor="middle" class="m">{k ? "Norm 之後：長度一致" : "Norm 之前：長短不一"}</text>
  {/each}
  <path class="arr" d="M 134 62 H 178" /><text x="156" y="54" text-anchor="middle">RMSNorm</text>
  <Tex x={300} y={40} muted tex={"q"} /><Tex x={300} y={84} muted tex={"k"} />
  <line x1="286" y1="36" x2="296" y2="36" stroke="var(--attn)" stroke-width="2" /><line x1="286" y1="80" x2="296" y2="80" stroke="var(--rope)" stroke-width="2" />
</Figure>
