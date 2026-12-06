<script>
  import Figure from "./Figure.svelte";
  const seg = [["時間 t", 16, "var(--emb)"], ["高 h", 24, "var(--rope)"], ["寬 w", 24, "var(--mlp)"]];
  let x0 = 0;
  const bars = seg.map(([l, n, c]) => { const r = { l, n, c, x: 20 + x0 * 3.6 }; x0 += n; return r; });
</script>
<Figure viewBox="0 0 320 120" caption="head 維度分成三段（Qwen2.5-VL 為 16 / 24 / 24 個頻率），各自用 token 的 (t, h, w) 位置旋轉">
  {#each bars as b}<rect x={b.x} y="14" width={b.n * 3.6 - 2} height="18" rx="3" fill={b.c} fill-opacity=".25" stroke={b.c} /><text x={b.x + 4} y="27">{b.l}</text>{/each}
  {#each Array(3) as _, i}{#each Array(4) as _, j}
    <rect x={30 + j * 22} y={48 + i * 22} width="20" height="20" rx="2" class="b emb" /><text x={40 + j * 22} y={61 + i * 22} text-anchor="middle" class="m">{i},{j}</text>
  {/each}{/each}
  <text x="128" y="64" class="m">影像 patch：(h, w) 是在圖上的座標</text>
  <text x="128" y="84" class="m">文字 token：t = h = w = 序列位置</text>
  <text x="128" y="104" class="m">（退化成一般 RoPE）</text>
</Figure>
