<!-- 較早加入、原本沒有圖解的術語：cross-attention、ALiBi、DSA 的索引器、MSA 的區塊選擇、Engram -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  let { name } = $props();
  // ALiBi：兩個 head 的斜率，距離越遠扣越多（顏色越淡）
  const N = 8;
  const bias = m => { const out = []; for (let i = 0; i < N; i++) for (let j = 0; j <= i; j++) out.push({ i, j, d: i - j, a: Math.exp(-m * (i - j)) }); return out; };
  // DSA：索引器給 10 個歷史 token 打分數，挑 top-3
  const score = [.2, .85, .1, .3, .9, .15, .05, .7, .25, .4];
  const top = new Set([...score.keys()].sort((a, b) => score[b] - score[a]).slice(0, 3));
  // MSA：16 個歷史 token 分成 4 個區塊（最後一塊是目前所在的區塊），兩個 GQA 組的 token 分數
  const MS = [[.2, .3, .1, .25, .15, .9, .2, .1, .3, .2, .4, .1, .2, .3, .1, .2], [.6, .2, .7, .3, .1, .2, .15, .1, .2, .3, .1, .2, .1, .2, .3, .1]];
  const bmax = sc => [0, 1, 2, 3].map(b => Math.max(...sc.slice(b * 4, b * 4 + 4)));
  const pickMs = sc => { const m = bmax(sc).slice(0, 3); return new Set([m.indexOf(Math.max(...m)), 3]); };
  const tx = j => 86 + j * 13 + Math.floor(j / 4) * 8;
</script>

{#if name === "cross-attn"}
  <Figure title="Q 來自自己，K、V 來自另一段序列" viewBox="0 0 320 112" caption="上排是 encoder（或影像 encoder）的輸出，下排是 decoder 正在產生的序列。decoder 的每個 token 用自己的 Q 去查 encoder 全部的 K、V，兩邊長度可以不同。encoder 的 K、V 只要算一次，之後每一步都共用">
    <text x="8" y="24" class="m">encoder 輸出</text>
    {#each Array(6) as _, i}<rect x={92 + i * 36} y="10" width="30" height="20" rx="3" class="b emb" /><text x={107 + i * 36} y="24" text-anchor="middle" class="m">K,V</text>{/each}
    <text x="8" y="94" class="m">decoder</text>
    {#each Array(4) as _, i}<rect x={92 + i * 36} y="80" width="30" height="20" rx="3" class="b attn" /><text x={107 + i * 36} y="94" text-anchor="middle" class="m">Q</text>{/each}
    {#each Array(6) as _, k}<line x1={200} y1="80" x2={107 + k * 36} y2="30" class="ln" stroke="var(--attn)" stroke-opacity=".55" />{/each}
    <text x="240" y="64" class="m">最新的 token 讀取</text>
    <text x="240" y="76" class="m">encoder 的全部位置</text>
  </Figure>
{:else if name === "alibi"}
  <Figure title="距離越遠，分數扣越多" viewBox="0 0 340 116" caption={"不用位置向量，直接在 attention 分數上減去 $m_h\\cdot$ 距離（顏色越淡代表扣越多）。斜率 $m_h$ 每個 head 不同：斜率大的 head 幾乎只看附近（左），斜率小的還看得到很遠（中）"}>
    {#each [[10, 0.9, "斜率大的 head"], [108, 0.18, "斜率小的 head"]] as [x0, m, label]}
      {#each bias(m) as c}<rect x={x0 + c.j * 10} y={12 + c.i * 10} width="9" height="9" rx="1" fill="color-mix(in srgb, var(--attn) {Math.round(100 * c.a)}%, var(--bg))" stroke="var(--line)" stroke-width=".4" />{/each}
      <text x={x0 + 40} y="104" text-anchor="middle" class="m">{label}</text>
    {/each}
    <text x="212" y="24" class="m">最新的 token 對前文的距離</text>
    {#each Array(8) as _, d}<rect x={212 + d * 14} y="32" width="12" height="12" rx="1" fill="var(--bg)" stroke="var(--line)" stroke-width=".5" /><text x={218 + d * 14} y="56" text-anchor="middle" class="m">{7 - d}</text>{/each}
    <text x="212" y="74" class="m">分數 − 斜率 × 距離</text>
    <Tex x={212} y={96} tex={"q_i^\\top k_j-m_h(i-j)"} />
  </Figure>
{:else if name === "dsa-index"}
  <Figure title="先用便宜的索引器挑位置，再做完整 attention" viewBox="0 0 320 120" caption="索引器用很小的 query、key（低維、FP8）幫所有歷史 token 打分數，計算量很小。只有分數最高的 top-k 個位置（這裡是 3 個，實際是 2048 個）會被讀出完整的 K、V，交給主 attention">
    <text x="8" y="22" class="m">歷史 token</text>
    {#each score as s, i}<rect x={70 + i * 24} y="10" width="20" height="18" rx="3" class="b" class:attn={top.has(i)} /><text x={80 + i * 24} y="23" text-anchor="middle" class="m">{i}</text>{/each}
    <text x="8" y="58" class="m">索引器分數</text>
    {#each score as s, i}<rect x={72 + i * 24} y={70 - s * 30} width="16" height={s * 30} fill={top.has(i) ? "var(--attn)" : "var(--edge)"} fill-opacity={top.has(i) ? 1 : .35} />{/each}
    <line x1="68" y1="70" x2="312" y2="70" class="ln" />
    <text x="8" y="100" class="m">主 attention</text>
    <rect x="70" y="86" width="120" height="22" rx="4" class="b attn" /><text x="130" y="101" text-anchor="middle">只讀 top-3 的 K、V</text>
    {#each [...top] as i}<path d="M {80 + i * 24} 72 L {Math.min(180, Math.max(80, 80 + i * 24))} 86" class="ln" stroke="var(--attn)" />{/each}
    <text x="200" y="101" class="m">每步 O(k) 而不是 O(T)</text>
  </Figure>
{:else if name === "msa-block"}
  <Figure title="每個 GQA 組各自挑區塊" viewBox="0 0 320 132" caption="前文每 4 個 token 一個區塊（實際是 128 個），最後一塊是目前所在的區塊，一定會讀。索引器替每個 token 打分數，區塊分數取區塊內的最大值。每個 GQA 組有自己的索引 query，挑出分數最高的區塊（這裡是 1 個，實際是 16 個），同組的 query head 只讀這些區塊的 K、V">
    <text x="8" y="22" class="m">前文</text>
    {#each Array(16) as _, j}<rect x={tx(j)} y="11" width="11" height="14" rx="2" class="b" class:attn={j >= 12} />{/each}
    {#each [0, 1, 2, 3] as b}<text x={tx(b * 4) + 24} y="36" text-anchor="middle" class="m">{b === 3 ? "目前的區塊" : "區塊 " + (b + 1)}</text>{/each}
    {#each MS as sc, g}
      {@const y0 = 48 + g * 40}
      {@const pk = pickMs(sc)}
      <text x="8" y={y0 + 14} class="m">組 {g + 1} 的分數</text>
      {#each sc as v, j}<rect x={tx(j) + 2} y={y0 + 24 - v * 24} width="7" height={v * 24} fill={pk.has(Math.floor(j / 4)) ? "var(--attn)" : "var(--edge)"} fill-opacity={pk.has(Math.floor(j / 4)) ? 1 : .35} />{/each}
      {#each [0, 1, 2] as b}{#if pk.has(b)}<rect x={tx(b * 4) - 2} y={y0 - 2} width="54" height="28" rx="3" fill="none" stroke="var(--attn)" stroke-width="1.2" /><text x={tx(b * 4) + 56} y={y0 + 6} class="m">max</text>{/if}{/each}
      <line x1="84" y1={y0 + 24.5} x2="312" y2={y0 + 24.5} stroke="var(--line)" />
    {/each}
  </Figure>
{:else if name === "engram"}
  <Figure title="用最近幾個 token 查表，加回 residual" viewBox="0 0 320 120" caption="把目前和前面幾個 token 組成 n-gram（這裡是「台北」「車站」），算出雜湊值去一張很大的表查向量。查表不需要矩陣乘法，表可以放在 CPU 記憶體；gate 依目前的 hidden state 決定要寫入多少">
    <text x="8" y="24" class="m">最近 2 個 token</text>
    <rect x="84" y="10" width="40" height="20" rx="3" class="b" /><text x="104" y="24" text-anchor="middle">台北</text>
    <rect x="128" y="10" width="40" height="20" rx="3" class="b" /><text x="148" y="24" text-anchor="middle">車站</text>
    <path d="M 126 30 V 44" class="arr" /><text x="134" y="42" class="m">hash</text>
    <rect x="84" y="46" width="84" height="16" rx="3" class="b" /><text x="126" y="58" text-anchor="middle" class="m mono">#40213</text>
    <path d="M 168 54 H 196" class="arr" />
    <text x="200" y="10" class="m">嵌入表（很大）</text>
    {#each Array(6) as _, r}<rect x="200" y={14 + r * 10} width="80" height="9" fill={r === 3 ? "var(--emb)" : "var(--bg)"} stroke="var(--line)" stroke-width=".5" />{/each}
    <path d="M 240 74 V 88" class="arr" />
    <rect x="212" y="90" width="56" height="18" rx="3" class="b norm" /><text x="240" y="103" text-anchor="middle" class="m">gate</text>
    <line x1="8" y1="99" x2="196" y2="99" class="ln" stroke-width="2" /><text x="8" y="114" class="m">residual stream</text>
    <circle cx="190" cy="99" r="7" class="b" /><text x="190" y="102.5" text-anchor="middle" class="m">+</text>
    <path d="M 212 99 H 199" class="arr" />
  </Figure>
{/if}
