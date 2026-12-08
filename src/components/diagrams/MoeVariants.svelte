<!-- MoE 的各種做法：router 怎麼打分數、expert 的結構和層的配置、負載平衡。比較圖（cmp-moe-*）和術語圖（moe-*）共用同一組面板 -->
<script>
  import Figure from "./Figure.svelte";
  let { name } = $props();
  const A = "var(--attn)", M = "var(--mlp)", N = "var(--norm)";
  const mix = (c, p) => `color-mix(in srgb, ${c} ${p}%, var(--bg))`;
  const fl = Math.floor;

  // ── Router：8 個 expert 的 logits，選 2 個 ──
  const L = [1.2, -.3, 2.1, .4, 1.7, -.8, .9, .1];
  const softmax = v => { const e = v.map(Math.exp), s = e.reduce((a, b) => a + b); return e.map(x => x / s); };
  const sig = v => 1 / (1 + Math.exp(-v));
  const topk = (v, k) => new Set([...v.keys()].sort((a, b) => v[b] - v[a]).slice(0, k));
  const SIG = L.map(sig), BIAS = [0, 0, -.35, 0, 0, 0, .45, 0];
  const SPS = L.map(v => Math.sqrt(Math.log1p(Math.exp(v))));
  // 分組：4 組，每組 2 個 expert；組分數 = 組內最高分，選 2 組
  const grpScore = [0, 1, 2, 3].map(g => Math.max(SIG[2 * g], SIG[2 * g + 1]));
  const grpPick = topk(grpScore, 2);
  const inPicked = i => grpPick.has(fl(i / 2));
  const R = {
    softmax: { t: "Softmax → top-k", sub: "機率互相競爭", v: softmax(L), sel: topk(softmax(L), 2), s: 60 },
    "topk-softmax": { t: "Top-k → softmax", sub: "只在選中的 k 個裡 softmax", v: L.map(x => (x + 1) / 3.2), sel: topk(L, 2), s: 40, logit: true },
    sigmoid: { t: "Sigmoid + bias", sub: "各自打分，bias 只影響選誰", v: SIG, sel: topk(SIG.map((x, i) => x + BIAS[i]), 2), s: 42, bias: true },
    top1: { t: "Sigmoid top-1", sub: "只選 1 個，sigmoid 當權重", v: SIG, sel: topk(SIG, 1), s: 42 },
    sqrtsoftplus: { t: "√softplus", sub: "分數成長比 sigmoid 平緩", v: SPS, sel: topk(SPS, 2), s: 30 },
    group: { t: "分組選擇", sub: "先選 2 組，再從組內選 top-k", v: SIG, sel: topk(SIG.map((x, i) => inPicked(i) ? x : -1), 2), s: 42, group: true },
  };

  // ── 結構 ──
  const S = {
    coarse: { t: "少量大 expert", sub: "8 選 2" },
    fine: { t: "大量小 expert", sub: "32 選 8（實際上百個）" },
    shared: { t: "Shared expert", sub: "每個 token 都會跑" },
    gated: { t: "Gated shared expert", sub: "shared 的輸出乘上 gate" },
    "dense-first": { t: "前幾層 dense", sub: "前面用一般 FFN" },
    interleave: { t: "交錯", sub: "MoE 和 dense 輪流" },
    latent: { t: "Latent MoE", sub: "expert 在較小的維度裡算" },
    plain: { t: "一般 MoE", sub: "expert 在 hidden 維度裡算" },
  };
  const pickC = [1, 6], pickF = [2, 5, 9, 14, 19, 22, 27, 30], pickS = [3, 12];

  // ── 負載平衡：4 個 expert 被選到的次數 ──
  const USE = [9, 3, 5, 2];
  const B = {
    aux: { t: "Aux loss", sub: "不平均就加大 loss" },
    global: { t: "Global-batch aux loss", sub: "整個 batch 加總後才要平均" },
    free: { t: "Aux-free bias", sub: "調 bias，不加 loss" },
  };
</script>

{#snippet frame(x, y, w, h, t, sub)}
  <rect x={x + 2} y={y + 2} width={w - 4} height={h - 4} rx="6" fill="none" stroke="var(--line)" />
  <text x={x + w / 2} y={y + 16} text-anchor="middle" font-weight="600">{t}</text>
  {#if sub}<text x={x + w / 2} y={y + h - 9} text-anchor="middle" class="m">{sub}</text>{/if}
{/snippet}

{#snippet router(x, y, key)}
  {@const r = R[key]}
  {@render frame(x, y, 160, 104, r.t, r.sub)}
  {#if r.group}{#each [0, 1, 2, 3] as g}<rect x={x + 18 + g * 34} y={y + 22} width="30" height="62" rx="3" fill={grpPick.has(g) ? mix(N, 18) : "none"} stroke={grpPick.has(g) ? N : "var(--line)"} stroke-dasharray={grpPick.has(g) ? null : "2 2"} />{/each}{/if}
  <line x1={x + 16} y1={y + 70.5} x2={x + 152} y2={y + 70.5} stroke="var(--line)" />
  {#each r.v as v, i}
    {@const bx = x + 22 + i * 17}
    <rect x={bx} y={y + 70 - v * r.s} width="11" height={v * r.s} fill={r.sel.has(i) ? A : "var(--edge)"} fill-opacity={r.sel.has(i) ? .85 : .35} />
    {#if r.bias && BIAS[i]}<path d={`M ${bx + 5.5} ${y + 70 - v * r.s} v ${-BIAS[i] * 30}`} class="arr" stroke={M} style:stroke={M} /><text x={bx + 5.5} y={y + 66 - v * r.s - Math.max(0, BIAS[i]) * 30} text-anchor="middle" class="m" style:font-size="7px" style:fill={M}>{BIAS[i] > 0 ? "+b" : "−b"}</text>{/if}
    <text x={bx + 5.5} y={y + 80} text-anchor="middle" class="m" style:font-size="7px">E{i + 1}</text>
  {/each}
  {#if r.logit}<text x={x + 152} y={y + 32} text-anchor="end" class="m" style:font-size="7px">高度：logit</text>{/if}
{/snippet}

{#snippet experts(x, y, n, cols, w, h, gap, picked, color = A)}
  {#each Array(n) as _, i}<rect x={x + (i % cols) * (w + gap)} y={y + fl(i / cols) * (h + gap)} width={w} height={h} rx="2" fill={picked.includes(i) ? color : "var(--bg)"} fill-opacity={picked.includes(i) ? .8 : 1} stroke="var(--edge)" stroke-width=".6" />{/each}
{/snippet}

{#snippet struct(x, y, key)}
  {@const s = S[key]}
  {@render frame(x, y, 120, 100, s.t, s.sub)}
  {#if key === "coarse"}
    {@render experts(x + 14, y + 30, 8, 4, 20, 18, 4, pickC)}
  {:else if key === "fine"}
    {@render experts(x + 16, y + 28, 32, 8, 8, 8, 3, pickF)}
  {:else if key === "shared" || key === "gated"}
    <rect x={x + 14} y={y + 28} width="92" height="14" rx="3" fill={mix(N, 45)} stroke={N} /><text x={x + 60} y={y + 38.5} text-anchor="middle" class="m">shared</text>
    {#if key === "gated"}<circle cx={x + 106} cy={y + 35} r="6" class="b" /><text x={x + 106} y={y + 38} text-anchor="middle" class="m" style:font-size="7px">σ</text>{/if}
    {@render experts(x + 16, y + 50, 16, 8, 8, 8, 3, pickS)}
  {:else if key === "dense-first" || key === "interleave"}
    {#each Array(6) as _, l}
      {@const moe = key === "dense-first" ? l >= 2 : l % 2 === 1}
      <rect x={x + 30} y={y + 72 - l * 9} width="60" height="7" rx="1.5" fill={moe ? mix(M, 75) : mix("var(--mlp-2)", 35)} stroke={moe ? M : "var(--mlp-2)"} stroke-width=".6" />
      <text x={x + 94} y={y + 78 - l * 9} class="m" style:font-size="6.5px">{moe ? "MoE" : "FFN"}</text>
    {/each}
    <text x={x + 26} y={y + 78} text-anchor="end" class="m" style:font-size="6.5px">第 1 層</text>
  {:else if key === "latent" || key === "plain"}
    {@const lat = key === "latent"}
    <rect x={x + 10} y={y + 28} width="10" height="44" rx="2" fill={mix("var(--emb)", 50)} /><text x={x + 15} y={y + 80} text-anchor="middle" class="m" style:font-size="6.5px">H</text>
    {#if lat}<path d={`M ${x + 22} ${y + 52} h 8`} class="arr" /><rect x={x + 32} y={y + 40} width="8" height="24" rx="2" fill={mix("var(--emb)", 30)} /><text x={x + 36} y={y + 72} text-anchor="middle" class="m" style:font-size="6.5px">latent</text>{/if}
    <path d={`M ${x + (lat ? 42 : 22)} ${y + 52} h 8`} class="arr" />
    {#each [0, 1, 2] as e}<rect x={x + (lat ? 52 : 32)} y={y + 30 + e * 15} width={lat ? 26 : 46} height={lat ? 9 : 12} rx="2" fill={e === 1 ? mix(A, 70) : "var(--bg)"} stroke="var(--edge)" stroke-width=".6" />{/each}
    <path d={`M ${x + (lat ? 80 : 80)} ${y + 52} h 8`} class="arr" />
    {#if lat}<rect x={x + 90} y={y + 40} width="8" height="24" rx="2" fill={mix("var(--emb)", 30)} /><path d={`M ${x + 99} ${y + 52} h 5`} class="arr" />{/if}
    <rect x={x + (lat ? 106 : 90)} y={y + 28} width="8" height="44" rx="2" fill={mix("var(--emb)", 50)} />
  {/if}
{/snippet}

{#snippet balance(x, y, key)}
  {@const b = B[key]}
  {@render frame(x, y, 160, 104, b.t, b.sub)}
  {#if key === "global"}
    {#each [[USE, 0], [[2, 6, 3, 7], 1]] as [u, k]}
      <text x={x + 14} y={y + 34 + k * 22} class="m" style:font-size="7px">batch {k + 1}</text>
      {#each u as v, i}<rect x={x + 50 + i * 12} y={y + 38 + k * 22 - v * 2} width="9" height={v * 2} fill="var(--edge)" fill-opacity=".5" />{/each}
    {/each}
    <path d={`M ${x + 102} ${y + 44} h 10`} class="arr" />
    {#each [11, 9, 8, 9] as v, i}<rect x={x + 116 + i * 9} y={y + 72 - v * 2.4} width="7" height={v * 2.4} fill={A} fill-opacity=".8" />{/each}
    <text x={x + 132} y={y + 82} text-anchor="middle" class="m" style:font-size="7px">加總</text>
  {:else}
    {#each USE as v, i}
      {@const bx = x + 40 + i * 22}
      <rect x={bx} y={y + 76 - v * 5} width="14" height={v * 5} fill={A} fill-opacity=".75" />
      <text x={bx + 7} y={y + 86} text-anchor="middle" class="m" style:font-size="7px">E{i + 1}</text>
      {#if key === "free"}{@const d = v > 4 ? -1 : 1}<text x={bx + 7} y={y + 72 - v * 5} text-anchor="middle" class="m" style:font-size="7px" style:fill={M}>{d < 0 ? "b↓" : "b↑"}</text>{/if}
    {/each}
    <line x1={x + 36} y1={y + 76 - 4.75 * 5} x2={x + 128} y2={y + 76 - 4.75 * 5} stroke={M} stroke-dasharray="3 2" />
    {#if key === "aux"}<text x={x + 130} y={y + 40} class="m" style:font-size="7px">+ 平衡 loss</text>{/if}
  {/if}
{/snippet}

{#if name === "cmp-moe-routing"}
  <Figure tall viewBox="0 0 480 208" caption="同樣 8 個 expert、每個 token 選 2 個（紫色是被選中的）。softmax 讓所有 expert 的機率互相競爭；gpt-oss 先用 logits 挑出 top-k 再 softmax；sigmoid 讓每個 expert 各自打分，DeepSeek V3 之後還會加上只影響「選誰」的 bias（橘色箭頭）；Llama 4 只選 1 個；DeepSeek V4 改用 √softplus；分組選擇先挑出分數最高的 2 組（綠框），只在這些組裡選 expert，限制每個 token 要送到幾台機器">
    {#each Object.keys(R) as k, i}{@render router((i % 3) * 160, fl(i / 3) * 104, k)}{/each}
  </Figure>
{:else if name === "cmp-moe-structure"}
  <Figure tall viewBox="0 0 480 200" caption="紫色是這個 token 被選中的 expert，綠色是每個 token 都會跑的 shared expert。相同的總參數下，切成越多、越小的 expert，可以組合的方式越多；shared expert 負責所有 token 都需要的通用知識。層的配置決定哪幾層用 MoE。Latent MoE 先把 hidden 投影到較小的維度再進 expert，expert 的權重和傳輸量都變小">
    {#each ["coarse", "fine", "shared", "gated", "dense-first", "interleave", "latent"] as k, i}{@render struct((i % 4) * 120, fl(i / 4) * 100, k)}{/each}
  </Figure>
{:else if name === "cmp-moe-balance"}
  <Figure tall viewBox="0 0 480 104" caption="expert 被選到的次數不平均時，少數 expert 塞爆、其他閒置，訓練和推論都變慢。aux loss 把不平均程度加進 loss，但會干擾主要的訓練目標；global-batch 版本只要求整個 batch 加總後平均，允許每個 micro-batch 有偏好；aux-free 不加 loss，直接調整每個 expert 的 bias（虛線是平均）">
    {#each Object.keys(B) as k, i}{@render balance(i * 160, 0, k)}{/each}
  </Figure>
{:else if name === "moe-router"}
  <Figure title="softmax 互相競爭，sigmoid 各自打分" viewBox="0 0 320 104" caption="softmax 的機率總和是 1，一個 expert 分數變高，其他的就變低；sigmoid 讓每個 expert 各自得到 0–1 的分數，選中之後再把被選中的分數正規化當權重。DeepSeek V3 之後的 sigmoid router 還會加上只影響「選誰」的 bias">
    {@render router(0, 0, "softmax")}{@render router(160, 0, "sigmoid")}
  </Figure>
{:else if name === "moe-group"}
  <Figure title="先選組，再選 expert" viewBox="0 0 320 104" caption="expert 分散在不同的機器上。一般的 top-k 可能選到分散在很多台機器的 expert；分組選擇先依每組的最高分挑出 2 組，只在這些組裡選 expert，每個 token 最多只要送到 2 組，減少跨機器的傳輸">
    {@render router(0, 0, "sigmoid")}{@render router(160, 0, "group")}
  </Figure>
{:else if name === "moe-shared"}
  <Figure title="每個 token 都會跑的 shared expert" viewBox="0 0 320 100" caption="shared expert 不經過 router，每個 token 都會執行，負責大家都需要的通用功能，routed expert 就能更專門。Qwen2-MoE、Qwen3-Next、Qwen3.5 另外用 sigmoid gate 決定 shared expert 的輸出要加多少">
    <g transform="translate(20 0)">{@render struct(0, 0, "shared")}</g><g transform="translate(180 0)">{@render struct(0, 0, "gated")}</g>
  </Figure>
{:else if name === "moe-fine"}
  <Figure title="同樣的參數量，切得更細" viewBox="0 0 320 100" caption="Mixtral 用 8 個大 expert 選 2 個；DeepSeek V3 用 256 個小 expert 選 8 個。每個 token 用到的參數量差不多，但小 expert 的組合方式多很多，每個 expert 可以學得更專門">
    <g transform="translate(20 0)">{@render struct(0, 0, "coarse")}</g><g transform="translate(180 0)">{@render struct(0, 0, "fine")}</g>
  </Figure>
{:else if name === "moe-layout"}
  <Figure title="哪幾層用 MoE" viewBox="0 0 320 100" caption="DeepSeek V3 的前 3 層、Kimi K2 的第 1 層用一般的 FFN，因為最前面的層路由還不穩定；Llama 4 Maverick 讓 MoE 層和 dense 層交替，總參數和傳輸量都比較少">
    <g transform="translate(20 0)">{@render struct(0, 0, "dense-first")}</g><g transform="translate(180 0)">{@render struct(0, 0, "interleave")}</g>
  </Figure>
{:else if name === "moe-latent"}
  <Figure title="expert 在較小的維度裡計算" viewBox="0 0 320 100" caption="一般 MoE 的 expert 輸入輸出都是 hidden 維度 H。Latent MoE 先把 hidden 投影到較小的 latent 維度，expert 在 latent 裡計算，再投影回 H。每個 expert 的權重變小，token 在機器之間傳的資料也變少，同樣的預算可以放更多 expert">
    <g transform="translate(20 0)">{@render struct(0, 0, "plain")}</g><g transform="translate(180 0)">{@render struct(0, 0, "latent")}</g>
  </Figure>
{:else if name === "moe-aux-loss"}
  <Figure title="把不平均加進 loss" viewBox="0 0 320 104" caption="aux loss 計算每個 expert 實際被選到的比例和 router 給的平均機率，兩者越集中在少數 expert，loss 越大。Global-batch 的版本在整個 batch（甚至跨裝置）加總後才計算，允許某些資料偏好特定的 expert">
    {@render balance(0, 0, "aux")}{@render balance(160, 0, "global")}
  </Figure>
{/if}
