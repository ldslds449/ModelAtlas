<!-- sliding window 疊很多層：每層多看 w−1 個 token，遠處資訊一層層傳上來 -->
<script>
  import Figure from "./Figure.svelte";
  const N = 10, X = 58, s = 25, rows = ["第 3 層", "第 2 層", "第 1 層", "輸入"], w = 3, last = N - 1;
  const from = r => last - (w - 1) * r;   // 第 r 列（0 = 最上面）會影響輸出的最左邊位置
  const y = r => 8 + r * 26;
</script>
<Figure title="疊幾層就看得更遠" viewBox="0 0 320 116" caption="window = 3 時，每層只看自己和前 2 個 token；但疊 3 層之後，第 3 層的 t₁₀ 已經間接用到 t₄ 的資訊。可見範圍每多一層就多 $w-1$ 個 token">
  <polygon points="{X + last * s + 9},{y(0) + 16} {X + from(3) * s},{y(3)} {X + last * s + 20},{y(3)} {X + last * s + 20},{y(0) + 16}" fill="var(--attn)" fill-opacity=".08" />
  {#each rows as lab, r}
    <text x="4" y={y(r) + 12} class="m">{lab}</text>
    {#each Array(N) as _, i}
      {@const on = i >= from(r) && (r > 0 || i === last)}
      <rect x={X + i * s} y={y(r)} width="20" height="16" rx="3" class={on ? "b attn" : "b off"} stroke-width={r === 0 && on ? 1.8 : 1} />
      {#if r === 3}<text x={X + i * s + 10} y={y(r) + 12} text-anchor="middle" class="m">{i + 1}</text>{/if}
    {/each}
    {#if r < 3}
      {#each Array(w) as _, k}{@const j = last - k}<path class="ln" stroke="var(--attn)" stroke-opacity=".5" d="M {X + (r === 0 ? last : from(r)) * s + 10} {y(r) + 16} L {X + (r === 0 ? j : from(r) - k) * s + 10} {y(r + 1)}" />{/each}
    {/if}
  {/each}
</Figure>
