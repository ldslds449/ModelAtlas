<!-- Normalization：LayerNorm vs RMSNorm、DyT，以及 norm 的種類和放的位置的比較 -->
<script>
  import Figure from "./Figure.svelte";
  let { name } = $props();
  const A = "var(--attn)", N = "var(--norm)";
  // 同一個 hidden 向量（6 維）經過不同的 normalization
  const X = [2, .5, 3.5, 1, 2.5, 1.5];
  const mean = X.reduce((a, b) => a + b) / X.length;
  const std = Math.sqrt(X.reduce((a, b) => a + (b - mean) ** 2, 0) / X.length);
  const rms = Math.sqrt(X.reduce((a, b) => a + b * b, 0) / X.length);
  const LN = X.map(v => (v - mean) / std), RMS = X.map(v => v / rms), DYT = X.map(v => Math.tanh(.6 * v));
  const TYPES = [
    ["LayerNorm", LN, "減平均、除標準差"],
    ["RMSNorm", RMS, "只除以均方根"],
    ["RMSNorm（1 + γ）", RMS, "權重存成 γ − 1"],
    ["QK-Norm", RMS, "q、k 各自正規化"],
    ["DyT", DYT, "tanh 壓縮，不算統計"],
  ];

  // Norm 的位置：branch 是分支上由下往上的方塊，main 是加完之後主路徑上的方塊
  const PLACE = [
    { t: "Post-LN", branch: ["F"], main: true, sub: "加完再 norm" },
    { t: "Pre-LN", branch: ["Norm", "F"], sub: "先 norm 再進子層" },
    { t: "Sandwich", branch: ["Norm", "F", "Norm"], sub: "前後各一個" },
    { t: "輸出端 Norm", branch: ["F", "Norm"], sub: "只 norm 子層的輸出" },
    { t: "DeepNorm", branch: ["F"], main: true, alpha: true, sub: "放大 residual 再 norm" },
  ];
</script>

{#snippet bars(x, y0, vals, c, w = 7, s = 9)}
  <line x1={x - 2} y1={y0 + .5} x2={x + vals.length * (w + 2)} y2={y0 + .5} stroke="var(--line)" />
  {#each vals as v, i}<rect x={x + i * (w + 2)} y={v > 0 ? y0 - v * s : y0} width={w} height={Math.abs(v) * s} fill={c} fill-opacity={c === A ? .85 : .5} />{/each}
{/snippet}
{#snippet box(cx, cy, label)}
  <rect x={cx - 15} y={cy - 7} width="30" height="14" rx="3" class={label === "F" ? "b attn" : "b norm"} /><text x={cx} y={cy + 3.5} text-anchor="middle" class="m" style:font-size="7.5px">{label === "F" ? "子層" : label}</text>
{/snippet}

{#if name === "ln-vs-rms"}
  <Figure title="同一個向量：LayerNorm 會置中，RMSNorm 只縮放" viewBox="0 0 320 120" caption="左邊是一個 6 維的 hidden 向量。LayerNorm 先減掉平均值再除以標準差，結果平均為 0、有正有負；RMSNorm 不減平均，只除以均方根，每個值的正負和相對大小都不變。兩者最後都再乘上可學習的 $\gamma$">
    {#each [["輸入", X, "var(--edge)"], ["LayerNorm", LN, A], ["RMSNorm", RMS, A]] as [t, v, c], k}
      <text x={46 + k * 104} y="14" text-anchor="middle" class="m">{t}</text>
      {@render bars(20 + k * 104, 72, v, c, 9, 13)}
    {/each}
    <path d="M 84 60 H 116" class="arr" /><path d="M 188 60 H 220" class="arr" />
  </Figure>

{:else if name === "dyt"}
  <Figure title="用 tanh 取代 normalization" viewBox="0 0 320 120" caption={"DyT 不計算平均或均方根，而是每個值各自通過 $\\gamma\\tanh(\\alpha x)+\\beta$：接近 0 的值幾乎不變，很大的值被壓到 ±1 附近。$\\alpha$ 是可學習的純量。效果和 LayerNorm 把極端值拉回來類似，但不需要跨維度的統計"}>
    <line x1="20" y1="60" x2="170" y2="60" stroke="var(--line)" /><line x1="95" y1="10" x2="95" y2="110" stroke="var(--line)" />
    <path d={Array.from({ length: 61 }, (_, k) => { const u = (k - 30) / 6; return `${k ? "L" : "M"} ${95 + u * 13} ${60 - Math.tanh(.8 * u) * 40}`; }).join(" ")} fill="none" stroke={A} stroke-width="2" />
    <path d="M 30 100 L 160 20" fill="none" stroke="var(--edge)" stroke-dasharray="3 3" />
    <text x="172" y="22" class="m">tanh(αx)：大的值被壓平</text>
    <text x="172" y="40" class="m">虛線：不做任何處理</text>
    <text x="200" y="76" class="m">輸入</text>
    {@render bars(200, 108, X.map(v => v * .6), "var(--edge)", 7, 9)}
    <text x="260" y="76" class="m">DyT</text>
    {@render bars(260, 108, DYT, A, 7, 14)}
  </Figure>

{:else if name === "cmp-norm-types"}
  <Figure tall viewBox="0 0 480 120" caption="同一個 6 維向量（灰）經過各種 normalization 之後（紫）。LayerNorm 減掉平均，輸出有正有負；RMSNorm 和它的變形只縮放，不改變正負；QK-Norm 用同樣的 RMSNorm，只是放在 attention 裡對 q、k 各做一次；DyT 不算任何統計，用 tanh 把大的值壓下來">
    {#each TYPES as [t, v, sub], k}
      {@const x = k * 96}
      <rect x={x + 2} y="2" width="92" height="108" rx="6" fill="none" stroke="var(--line)" />
      <text x={x + 48} y="17" text-anchor="middle" font-weight="600" style:font-size={t.length > 10 ? "9.5px" : null}>{t}</text>
      {@render bars(x + 10, 70, X.map(u => u * .5), "var(--edge)", 4.5, 9)}
      <path d={`M ${x + 45} 54 h 9`} class="arr" />
      {@render bars(x + 58, 70, v, A, 4.5, 14)}
      <text x={x + 48} y="101" text-anchor="middle" class="m">{sub}</text>
    {/each}
  </Figure>

{:else if name === "cmp-norm-placement"}
  <Figure tall viewBox="0 0 480 150" caption="每個面板是一個子層（attention 或 FFN）加上 residual。左邊的直線是 residual 主路徑，右邊是分支。Post-LN 和 DeepNorm 的主路徑上有 norm，越深越難訓練（DeepNorm 先把 residual 放大 α 倍來緩和）；Pre-LN 的主路徑完全不經過 norm，最常見；Sandwich 和輸出端 Norm 再對子層的輸出做 norm，限制每層加回去的大小">
    {#each PLACE as p, k}
      {@const x = k * 96}
      {@const mx = x + 30}
      {@const bx = x + 68}
      <rect x={x + 2} y="2" width="92" height="138" rx="6" fill="none" stroke="var(--line)" />
      <text x={x + 48} y="16" text-anchor="middle" font-weight="600">{p.t}</text>
      <!-- 主路徑 -->
      <path d={`M ${mx} 124 V ${p.main ? 58 : 56}`} class="arr" />
      {#if p.main}<path d={`M ${mx} 44 V 41`} class="ln" /><path d={`M ${mx} 27 V 21`} class="arr" />{:else}<path d={`M ${mx} 44 V 26`} class="arr" />{/if}
      <circle cx={mx} cy="50" r="6" class="b" /><text x={mx} y="53.5" text-anchor="middle" class="m">+</text>
      {#if p.main}{@render box(mx, 34, "Norm")}{/if}
      {#if p.alpha}<text x={mx - 4} y="96" text-anchor="end" class="m">×α</text>{/if}
      <!-- 分支 -->
      <path d={`M ${mx} 116 H ${bx} V 109`} class="ln" />
      {#each p.branch as b, i}{@render box(bx, 102 - i * 18, b)}{/each}
      <path d={`M ${bx} ${102 - (p.branch.length - 1) * 18 - 7} V 50 H ${mx + 7}`} class="arr" />
      <text x={x + 48} y="133" text-anchor="middle" class="m">{p.sub}</text>
    {/each}
  </Figure>
{/if}
