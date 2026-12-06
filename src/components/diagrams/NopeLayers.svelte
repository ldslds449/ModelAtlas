<!-- NoPE：大部分層用 RoPE（分數帶距離），穿插幾層不轉 Q、K（分數只看內容） -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  const L = 8, R = 34, cy = 92;
  const vec = (cx, a, col, lab, dy = 0) => ({ cx, x: cx + R * Math.cos(a), y: cy - R * Math.sin(a), col, lab, dy });
  const rope = [vec(80, 1.45, "var(--attn)", "q_m"), vec(80, 0.2, "var(--rope)", "k_n")];
  const nope = [vec(240, 1.05, "var(--attn)", "q"), vec(240, 0.45, "var(--rope)", "k")];
</script>
<Figure title="哪幾層不加位置" viewBox="0 0 320 146" caption="例：每 4 層有 1 層是 NoPE（Llama 4 的做法）。RoPE 層把 $q$、$k$ 依位置旋轉，分數會帶上兩個 token 的距離；NoPE 層不旋轉，比對時只看內容。兩種層都還是有因果遮罩">
  {#each Array(L) as _, i}
    {@const np = i % 4 === 3}
    <rect x={20 + i * 36} y="8" width="32" height="22" rx="4" class={np ? "b attn" : "b rope"} stroke-width={np ? 1.8 : 1} />
    <text x={36 + i * 36} y="23" text-anchor="middle" class="m">{np ? "NoPE" : "RoPE"}</text>
  {/each}
  <text x="20" y="44" class="m">第 1 層 → 第 8 層</text>
  {#each [rope, nope] as vs, g}
    <circle cx={vs[0].cx} cy={cy} r={R} class="ln dash" stroke-opacity=".45" />
    {#each vs as v}
      <line x1={v.cx} y1={cy} x2={v.x} y2={v.y} stroke={v.col} stroke-width="1.4" marker-end="url(#dga)" />
      <Tex x={v.x + 5} y={v.y + 2} muted tex={v.lab} />
    {/each}
    <text x={vs[0].cx} y="140" text-anchor="middle" class="m">{g ? "NoPE 層：位置不改變 q、k" : "RoPE 層：夾角含 (m−n)θ"}</text>
  {/each}
  <path d="M {80 + 16 * Math.cos(1.45)} {cy - 16 * Math.sin(1.45)} A 16 16 0 0 1 {80 + 16 * Math.cos(0.2)} {cy - 16 * Math.sin(0.2)}" fill="none" stroke="var(--rope)" stroke-width="1.2" />
</Figure>
