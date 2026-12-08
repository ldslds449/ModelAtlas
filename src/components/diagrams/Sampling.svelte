<!-- 取樣方法：greedy、temperature、top-k、top-p、min-p、repetition penalty、beam search（每個術語一張圖 + 比較圖） -->
<script>
  import Figure from "./Figure.svelte";
  let { name } = $props();
  const A = "var(--attn)", M = "var(--mlp)";
  // 「今天天氣很」之後 8 個候選 token 的 logits
  const TOK = ["好", "熱", "冷", "棒", "差", "晴", "不", "悶"];
  const Z = [3.2, 2.6, 2.2, 1.4, 1.0, .6, .2, -.4];
  const soft = (z, t = 1) => { const e = z.map(v => Math.exp(v / t)), s = e.reduce((a, b) => a + b); return e.map(v => v / s); };
  const P0 = soft(Z);
  const renorm = keep => { const s = P0.reduce((a, v, i) => a + (keep[i] ? v : 0), 0); return P0.map((v, i) => keep[i] ? v / s : 0); };
  const cum = P0.map((_, i) => P0.slice(0, i).reduce((a, b) => a + b, 0));
  const keepK = P0.map((_, i) => i < 3), keepP = cum.map(c => c < .8), keepMin = P0.map(v => v >= .15 * P0[0]);
  const PEN = soft(Z.map((v, i) => i === 0 ? v / 1.5 : v));   // 「好」前面出現過：logit 除以 1.5
  // [id, 標題, 說明, 新分布, 保留的候選]
  const S = [
    ["greedy", "Greedy", "只選最高的", P0.map((_, i) => +(i === 0)), P0.map((_, i) => i === 0)],
    ["temperature", "Temperature", "τ = 0.5 集中、1.5 變平", null, null],
    ["top-k", "Top-k", "k = 3", renorm(keepK), keepK],
    ["top-p", "Top-p", "累積到 p = 0.8", renorm(keepP), keepP],
    ["min-p", "Min-p", "≥ 最高者 × 0.15", renorm(keepMin), keepMin],
    ["rep-penalty", "Repetition penalty", "出現過的「好」被壓低", PEN, PEN.map(() => true)],
  ];
  const T05 = soft(Z, .5), T15 = soft(Z, 1.5);
  // beam search：每一步保留 2 條（B = 2）
  const BEAM = { root: "很", l1: [["好", .5, true], ["熱", .3, true], ["冷", .2, false]], l2: [[0, "啊", .45, true], [0, "，", .3, false], [1, "了", .4, true], [1, "啦", .2, false]] };
</script>

<!-- 一組長條：灰框是原本的機率，色塊是調整後的機率；被剔除的畫成虛線 -->
{#snippet bars(x, y0, bw, gap, H, q, keep, labels = true, temp = false)}
  <line x1={x - 2} y1={y0 + .5} x2={x + 8 * (bw + gap)} y2={y0 + .5} stroke="var(--line)" />
  {#each P0 as p, i}
    {@const bx = x + i * (bw + gap)}
    {#if temp}
      <rect x={bx} y={y0 - T05[i] * H} width={bw / 2} height={T05[i] * H} fill={A} />
      <rect x={bx + bw / 2} y={y0 - T15[i] * H} width={bw / 2} height={T15[i] * H} fill={M} fill-opacity=".8" />
    {:else}
      <rect x={bx} y={y0 - p * H} width={bw} height={p * H} fill="none" stroke="var(--edge)" stroke-width=".6" stroke-dasharray={keep[i] ? null : "2 2"} />
      {#if keep[i]}<rect x={bx} y={y0 - q[i] * H} width={bw} height={q[i] * H} fill={A} fill-opacity=".75" />{/if}
    {/if}
    {#if labels}<text x={bx + bw / 2} y={y0 + 10} text-anchor="middle" class="m" style:font-size={bw < 10 ? "7px" : null}>{TOK[i]}</text>{/if}
  {/each}
{/snippet}
{#snippet beam(x, y, sx, sy)}
  <rect x={x} y={y + 2 * sy - 7} width="16" height="14" rx="3" class="b" /><text x={x + 8} y={y + 2 * sy + 3.5} text-anchor="middle" class="m">{BEAM.root}</text>
  {#each BEAM.l1 as [t, p, keep], i}
    {@const cy = y + (i * 1.5 + .5) * sy}
    <line x1={x + 16} y1={y + 2 * sy} x2={x + sx} y2={cy} stroke={keep ? A : "var(--line)"} stroke-dasharray={keep ? null : "2 2"} />
    <rect x={x + sx} y={cy - 7} width="16" height="14" rx="3" class={keep ? "b attn" : "b off"} /><text x={x + sx + 8} y={cy + 3.5} text-anchor="middle" class="m">{t}</text>
  {/each}
  {#each BEAM.l2 as [par, t, p, keep], i}
    {@const py = y + (par * 1.5 + .5) * sy}
    {@const cy = y + i * sy}
    <line x1={x + sx + 16} y1={py} x2={x + 2 * sx} y2={cy} stroke={keep ? A : "var(--line)"} stroke-dasharray={keep ? null : "2 2"} />
    <rect x={x + 2 * sx} y={cy - 7} width="16" height="14" rx="3" class={keep ? "b attn" : "b off"} /><text x={x + 2 * sx + 8} y={cy + 3.5} text-anchor="middle" class="m">{t}</text>
  {/each}
{/snippet}

{#if name === "cmp-sampling"}
  <Figure tall viewBox="0 0 480 232" caption="同樣是「今天天氣很」之後的 8 個候選。灰框是模型原本的機率，紫色是調整後真正拿來取樣的機率，虛線是被剔除的候選。Temperature 的紫色是 τ = 0.5、橘色是 τ = 1.5。Beam search 不取樣，而是每一步保留機率最高的 B 條序列（這裡 B = 2）">
    {#each S as [id, t, sub, q, keep], k}
      {@const x = (k % 4) * 120}
      {@const y = Math.floor(k / 4) * 116}
      <rect x={x + 2} y={y + 2} width="116" height="112" rx="6" fill="none" stroke="var(--line)" />
      <text x={x + 60} y={y + 17} text-anchor="middle" font-weight="600">{t}</text>
      {@render bars(x + 14, y + 84, 9, 3.5, 60, q, keep, true, id === "temperature")}
      <text x={x + 60} y={y + 107} text-anchor="middle" class="m">{sub}</text>
    {/each}
    {@const bx = 2 * 120}
    <rect x={bx + 2} y="118" width="236" height="112" rx="6" fill="none" stroke="var(--line)" />
    <text x={bx + 120} y="133" text-anchor="middle" font-weight="600">Beam search</text>
    {@render beam(bx + 40, 142, 52, 16)}
    <text x={bx + 196} y="160" class="m" text-anchor="middle">每步保留</text><text x={bx + 196} y="174" class="m" text-anchor="middle">最好的 2 條</text>
    <text x={bx + 120} y="223" text-anchor="middle" class="m">比較整條序列的機率</text>
  </Figure>

{:else if name === "samp-beam"}
  <Figure title="每一步只保留最好的 B 條序列" viewBox="0 0 320 120" caption="B = 2：第一步從「很」延伸出所有候選，只留下機率最高的「好」「熱」兩條；下一步兩條各自延伸，再從全部的延伸裡選出整條序列機率最高的兩條。最後輸出機率最高的一整條序列，而不是每一步各自最好的 token">
    {@render beam(40, 20, 80, 26)}
    <text x="214" y="104" class="m">實線：保留　虛線：丟掉</text>
  </Figure>

{:else}
  {@const s = S.find(r => "samp-" + r[0] === name)}
  {#if s}
    <Figure title={s[1] + "：" + s[2]} viewBox="0 0 320 120" caption={{
      greedy: "每一步都選機率最高的 token，其他全部丟掉。同樣的輸入一定得到同樣的輸出，但容易一再重複同樣的句子",
      temperature: "logits 先除以 τ 再做 softmax。τ = 0.5（紫）讓機率集中到最高的幾個，回答更穩定；τ = 1.5（橘）讓分布變平，冷門的 token 也有機會被選到",
      "top-k": "只保留機率最高的 k 個候選（這裡 k = 3），重新正規化後再取樣。不管模型多有把握，候選數都固定是 k",
      "top-p": "從機率最高的開始累加，到總和超過 p 為止（這裡 p = 0.8），剩下的丟掉。模型很有把握時候選少，沒把握時候選多",
      "min-p": "只保留機率至少是最高者 0.15 倍的候選。門檻跟著最高機率變：模型很有把握時門檻高、候選少",
      "rep-penalty": "「好」在前文已經出現過，它的 logit 被除以 1.5，機率下降，其他 token 的機率相對提高。用來減少重複的字詞",
    }[s[0]]}>
      {@render bars(40, 96, 22, 8, 80, s[3], s[4], true, s[0] === "temperature")}
      <text x="300" y="20" text-anchor="end" class="m">灰框：原本的機率</text>
      <text x="300" y="34" text-anchor="end" class="m">{s[0] === "temperature" ? "紫：τ = 0.5　橘：τ = 1.5" : "紫色：調整後"}</text>
    </Figure>
  {/if}
{/if}
