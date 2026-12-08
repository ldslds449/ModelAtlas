<!--
  比較表上方的總覽圖：表格裡的每一列都畫一個小面板，用同一種畫法排在一起，方便直接比較。
  名稱是 cmp-<比較表 id>（見 src/lib/comparisons.js 的 diagram 欄位）。
-->
<script>
  import Figure from "./Figure.svelte";
  let { name } = $props();

  // 第 i 個面板的左上角（cols 欄，每格 pw × ph）
  const at = (i, cols, pw, ph) => [(i % cols) * pw, Math.floor(i / cols) * ph];
  const A = "var(--attn)", M = "var(--mlp)", E = "var(--emb)";
  const mix = (c, p) => `color-mix(in srgb, ${c} ${Math.round(p)}%, var(--bg))`;
  const fl = Math.floor;

  // ── Attention 的可見範圍：8 個 token 的遮罩（列 = query，欄 = key） ──
  const grid = (n, f) => { const o = []; for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) o.push({ i, j, c: f(i, j) }); return o; };
  const slide = w => (i, j) => i - j < w ? A : 0;
  const chunk = c => (i, j) => fl(i / c) === fl(j / c) ? A : 0;
  const pickB = [-1, 0, 0, 1];                                    // 每個 query 區塊（2 個 token 一塊）挑的過去區塊
  const sc8 = [.9, .2, .6, .1, .8, .3, .5, .4];                   // DSA 索引器分數
  const pickB2 = [-1, 0, 1, 0];                                   // MSA 第 2 個 GQA 組挑的區塊
  const blockPick = pk => (i, j) => fl(j / 2) === fl(i / 2) ? A : fl(j / 2) === pk[fl(i / 2)] ? M : 0;
  const top2 = i => new Set([...Array(i).keys()].sort((a, b) => sc8[b] - sc8[a]).slice(0, 2));
  const COMP = mix(E, 50);
  const RANGE = [
    ["Full", (i, j) => A, "看全部前文"],
    ["MLA", (i, j) => A, "全部，KV 存 latent"],
    ["Sliding", slide(3), "只看最近 3 個"],
    ["Chunked", chunk(4), "只看同一段"],
    ["固定稀疏", (i, j) => i - j < 2 || j === 0 || (i - j) % 3 === 0 ? A : 0, "位置事先決定"],
    ["NSA", (i, j) => i - j < 2 ? A : fl(j / 2) < fl(i / 2) ? (fl(j / 2) === pickB[fl(i / 2)] ? M : COMP) : 0, "摘要 + 挑選 + 視窗"],
    ["DSA", (i, j) => j === i ? A : top2(i).has(j) ? M : 0, "逐個 token 挑 top-k"],
    ["MSA", "msa", "每個 GQA 組各挑區塊"],
    ["MoBA", blockPick(pickB), "依內容挑區塊"],
    ["CSA", (i, j) => i - j < 2 ? A : fl(j / 2) === pickB[fl(i / 2)] ? COMP : 0, "4:1 壓縮後再挑"],
    ["HCA", (i, j) => i - j < 2 ? A : fl(j / 4) < fl(i / 4) ? COMP : 0, "128:1 壓縮全部讀"],
    ["Linear", () => "var(--attn-3)", "全部壓進狀態"],
    ["Hybrid", null, "3 層局部 + 1 層全域"],
  ];

  // ── Head 怎麼分配 K、V ──
  const GC = [A, M, E, "var(--rope)"];
  const qx = (x, n) => i => n === 4 ? x + 20 + i * 22 : x + 18 + i * 11;   // Q head 的左緣（MFA 有 8 個比較窄的 head）
  const HEADS = [
    { t: "MHA", n: 4, items: [0, 1, 2, 3].map(g => ({ g, l: "KV" })), sub: "每個 Q 一組 K、V" },
    { t: "GQA", n: 4, items: [0, 1].map(g => ({ g, l: "KV" })), sub: "2 個 Q 共用一組" },
    { t: "MQA", n: 4, items: [{ g: 0, l: "KV" }], sub: "全部共用一組" },
    { t: "MLA", n: 4, items: [{ g: 0, l: "c", cls: "emb", w: 30 }], rope: true, dash: true, sub: "存壓縮的 latent" },
    { t: "GTA", n: 4, items: [0, 1].map(g => ({ g, l: "S" })), rope: true, sub: "每組 1 份，K、V 共用" },
    { t: "GLA", n: 4, items: [0, 1].map(g => ({ g, l: "c" + "₁₂"[g], cls: "emb" })), dash: true, sub: "latent 分成 2 組" },
    { t: "MFA", n: 8, items: [{ g: 0, l: "KV" }], sub: "Q 更多更寬，1 組 K、V" },
    { t: "TPA", n: 4, items: [{ g: 0, l: "K 因子", w: 34 }, { g: 0, l: "V 因子", w: 34 }], all: true, sub: "只存外積的因子" },
  ];
  // 每個 cache 方塊的位置：依它對應的 Q head 置中
  const owners = (h, k) => h.all ? [...Array(h.n).keys()] : [...Array(h.n).keys()].filter(i => fl(i * h.items.length / h.n) === k);
  const itemX = (h, x, k) => {
    const w = h.items[k].w ?? 20;
    if (h.all) return x + 60 - (h.items.length * (w + 6) - 6) / 2 + k * (w + 6);
    const o = owners(h, k), qw = h.n === 4 ? 14 : 8, q = qx(x, h.n);
    return (q(o[0]) + q(o.at(-1)) + qw) / 2 - w / 2 - (h.rope ? 7 : 0);
  };

  // ── 以 head 為單位 ──
  const d1 = [3, 9, 4, 16, 3, 6], d2 = [3, 8, 4, 4, 3, 6], dd = d1.map((v, i) => Math.max(0, v - d2[i]) * 1.2);

  // ── 狀態更新：每列是狀態的一個維度，顏色深淺 = 舊記憶留下多少 ──
  const U = Array(6).fill(1), F6 = Array(6).fill(.55), V1 = [.95, .35, .75, .5, .9, .25], V2 = [.4, .85, .3, .95, .6, .7];
  const LIN = [
    ["Linear Attn", U, false, "不會忘", "累加"],
    ["RetNet", F6, false, "固定的 γ", "累加"],
    ["Lightning", F6, false, "固定衰減", "累加"],
    ["GLA", V1, false, "逐維，看輸入", "累加"],
    ["Mamba", V2, false, "逐通道，看輸入", "累加"],
    ["Mamba-2", F6, false, "純量，看輸入", "累加"],
    ["DeltaNet", U, true, "不衰減", "改寫同一個 key"],
    ["GDN", F6, true, "純量，看輸入", "改寫"],
    ["KDA", V1, true, "逐通道，看輸入", "改寫"],
    ["RWKV-7", V2, true, "逐通道，看輸入", "類似改寫"],
  ];

  // ── 平行化：每張卡存什麼。full / L / R / none ──
  const G = [A, M];
  const PAR = [
    { t: "DP", layer: () => "full", data: "samples", own: (g, k) => fl(k / 2) === g, sub: "切資料" },
    { t: "TP", layer: g => g ? "R" : "L", data: "samples", own: () => true, sub: "切每層的矩陣" },
    { t: "PP", layer: (g, l) => fl(l / 2) === g ? "full" : "none", data: "samples", own: () => true, sub: "切層" },
    { t: "EP", layer: (g, l) => l % 2 ? "experts" : "full", data: "samples", own: (g, k) => fl(k / 2) === g, sub: "切 expert" },
    { t: "CP", layer: () => "full", data: "seq", own: g => g, sub: "切序列" },
  ];

  // ── 量化：NF4 的 16 個等級 ──
  const NF4 = [-1, -.6962, -.5251, -.3949, -.2844, -.1848, -.0911, 0, .0796, .1609, .2461, .3379, .4407, .5626, .723, 1];
  const bell = (x, w) => Array.from({ length: 41 }, (_, k) => { const u = k / 20 - 1; return `${k ? "L" : "M"} ${x + u * w} ${-Math.exp(-u * u * 4.5) * 22}`; }).join(" ");
</script>

{#snippet frame(x, y, w, h, title, sub = "")}
  <rect x={x + 2} y={y + 2} width={w - 4} height={h - 4} rx="6" fill="none" stroke="var(--line)" />
  <text x={x + w / 2} y={y + 16} text-anchor="middle" font-weight="600">{title}</text>
  {#if sub}<text x={x + w / 2} y={y + h - 9} text-anchor="middle" class="m">{sub}</text>{/if}
{/snippet}
{#snippet mask(x0, y0, n, cell, f)}
  {#each grid(n, () => 0) as g}<rect x={x0 + g.j * cell} y={y0 + g.i * cell} width={cell - 1} height={cell - 1} rx="1" fill={f(g.i, g.j) || "var(--bg)"} stroke={f(g.i, g.j) ? "none" : "var(--line)"} stroke-width=".5" />{/each}
{/snippet}
{#snippet sw(x, y, fill, label, extra = "")}
  <rect {x} y={y - 9} width="10" height="10" rx="2" {fill} stroke={extra || "none"} stroke-width="1.4" /><text x={x + 15} {y} class="m">{label}</text>
{/snippet}
{#snippet cells(x, y, n, w, h, gap, fill, labels = [])}
  {#each Array(n) as _, k}<rect x={x + k * (w + gap)} {y} width={w} height={h} rx="2" fill={typeof fill === "function" ? fill(k) : fill} stroke="var(--edge)" stroke-width=".5" />{#if labels[k]}<text x={x + k * (w + gap) + w / 2} y={y + h / 2 + 3.5} text-anchor="middle" class="m">{labels[k]}</text>{/if}{/each}
{/snippet}

{#if name === "cmp-attn-range"}
  <Figure tall viewBox="0 0 480 338" caption="同樣 8 個 token，每列是一個 query，有顏色的格子是它讀得到的 key。MLA 看的範圍和 Full 一樣，差別在 KV cache 存壓縮的 latent（見 head 分配的比較）。NSA、MSA、MoBA、CSA 每 2 個 token 一個區塊（示意），HCA 每 4 個；DSA 依索引器分數逐個挑 token；MSA 每個 GQA 組各自挑區塊；CSA 先壓縮再挑，HCA 壓得更多但全部都讀；Linear 不保存原文，而是把全部前文壓進固定大小的狀態；Hybrid 是不同層用不同方式">
    {#each RANGE as [t, f, sub], k}
      {@const [x, y] = at(k, 5, 96, 106)}
      {@render frame(x, y, 96, 106, t, sub)}
      {#if f === "msa"}
        {#each [pickB, pickB2] as pk, g}
          <text x={x + 26 + g * 44} y={y + 34} text-anchor="middle" class="m" style:font-size="7px">組 {g + 1}</text>
          {@render mask(x + 6 + g * 44, y + 40, 8, 5, blockPick(pk))}
        {/each}
      {:else if f}{@render mask(x + 16, y + 24, 8, 8, f)}
      {:else}
        {#each [0, 1, 2, 3] as l}
          <text x={x + 16 + l * 22} y={y + 38} text-anchor="middle" class="m" style:font-size="7px">層 {l + 1}</text>
          {@render mask(x + 6 + l * 22, y + 44, 4, 5, l === 3 ? () => A : slide(2))}
          <text x={x + 16 + l * 22} y={y + 76} text-anchor="middle" class="m" style:font-size="7px">{l === 3 ? "全域" : "局部"}</text>
        {/each}
      {/if}
    {/each}
    {@render sw(10, 332, A, "讀原文")}
    {@render sw(110, 332, M, "依內容挑出的")}
    {@render sw(230, 332, COMP, "壓縮後的摘要")}
    {@render sw(350, 332, "var(--attn-3)", "壓進固定狀態")}
  </Figure>

{:else if name === "cmp-head-alloc"}
  <Figure tall viewBox="0 0 480 204" caption="上排是 query head（MFA 有 8 個），下排是每個 token 要存進 KV cache 的東西，同色代表共用同一份。MLA、GLA 存的是壓縮後的 latent（虛線：用的時候再還原成 K、V），GTA、MLA 另外存一個所有 head 共用的小 RoPE 向量（r）">
    {#each HEADS as h, p}
      {@const [x, y] = at(p, 4, 120, 102)}
      {@const q = qx(x, h.n)}
      {@const qw = h.n === 4 ? 14 : 8}
      {@render frame(x, y, 120, 102, h.t, h.sub)}
      {#each h.items as it, k}
        {@const ix = itemX(h, x, k)}
        {@const w = it.w ?? 20}
        {#each owners(h, k) as i}<line x1={q(i) + qw / 2} y1={y + 40} x2={ix + w / 2} y2={y + 64} stroke={GC[h.all ? 0 : it.g]} stroke-opacity=".6" stroke-dasharray={h.dash ? "2 2" : null} />{/each}
        <rect x={ix} y={y + 64} width={w} height="17" rx="3" class={"b " + (it.cls ?? "")} style:stroke={it.cls ? null : GC[it.g]} style:stroke-width="1.5" /><text x={ix + w / 2} y={y + 76} text-anchor="middle" class="m">{it.l}</text>
      {/each}
      {#if h.rope}{@const rx = itemX(h, x, h.items.length - 1) + (h.items.at(-1).w ?? 20) + 4}<rect x={rx} y={y + 68} width="11" height="11" rx="2" class="b rope" /><text x={rx + 5.5} y={y + 76.5} text-anchor="middle" class="m" style:font-size="7px">r</text>{/if}
      {#each Array(h.n) as _, i}<rect x={q(i)} y={y + 26} width={qw} height="14" rx="3" fill="var(--panel)" stroke={GC[h.all || h.items.length === 1 ? 0 : fl(i * h.items.length / h.n)]} />{#if h.n === 4}<text x={q(i) + 7} y={y + 36.5} text-anchor="middle" class="m">Q</text>{/if}{/each}
    {/each}
  </Figure>

{:else if name === "cmp-head-level"}
  <Figure tall viewBox="0 0 480 122" caption="MoH：router 依 token 選要用的 head。DuoAttention：只有少數 retrieval head 存完整 KV，其餘只存開頭（橘）和最近幾個。Hybrid heads：同一層裡 attention head 和 SSM head 並排。Differential：兩張 attention 分布相減，共同的雜訊抵消。Attention sink：多一個不對應任何 token 的分數，head 可以把注意力放在這裡">
    {@render frame(0, 0, 96, 122, "MoH", "每個 token 用 2 個")}
    <rect x="28" y="26" width="40" height="15" rx="3" class="b norm" /><text x="48" y="37" text-anchor="middle" class="m">router</text>
    {#each [1, 0, 0, 1] as on, k}
      {#if on}<line x1="48" y1="41" x2={21 + k * 18} y2="64" class="ln" />{/if}
      <rect x={14 + k * 18} y="64" width="14" height="22" rx="3" class={on ? "b attn" : "b off"} /><text x={21 + k * 18} y="78" text-anchor="middle" class="m">h{k + 1}</text>
    {/each}
    {@render frame(96, 0, 96, 122, "DuoAttention", "少數 head 存完整 KV")}
    <text x="106" y="38" class="m">retrieval head</text>
    {@render cells(106, 43, 8, 8, 9, 1, A)}
    <text x="106" y="70" class="m">streaming head</text>
    {@render cells(106, 75, 8, 8, 9, 1, k => k === 0 ? M : k >= 5 ? A : "var(--bg)")}
    {@render frame(192, 0, 96, 122, "Hybrid heads", "同一層兩種 head")}
    <path d="M 240 24 V 30 M 240 30 H 219 V 40 M 240 30 H 261 V 40" class="ln" />
    <rect x="202" y="40" width="34" height="24" rx="3" class="b attn" /><text x="219" y="56" text-anchor="middle" class="m">Attn</text>
    <rect x="244" y="40" width="34" height="24" rx="3" class="b" style:fill="var(--attn-3)" style:stroke="var(--attn)" /><text x="261" y="56" text-anchor="middle" class="m">SSM</text>
    <path d="M 219 64 V 76 L 235 86 M 261 64 V 76 L 245 86" class="ln" />
    <circle cx="240" cy="90" r="7" class="b" /><text x="240" y="93.5" text-anchor="middle" class="m">+</text>
    {@render frame(288, 0, 96, 122, "Differential", "相減後雜訊抵消")}
    {#each [[d1, "A₁", 44, "var(--edge)"], [d2, "−λA₂", 68, "var(--edge)"], [dd, "=", 92, A]] as [v, l, b, c]}
      <text x="298" y={b} class="m">{l}</text>
      {#each v as h, k}<rect x={324 + k * 9} y={b - h} width="7" height={h} fill={c} fill-opacity={c === A ? 1 : .5} />{/each}
      <line x1="322" y1={b + .5} x2="378" y2={b + .5} stroke="var(--line)" />
    {/each}
    {@render frame(384, 0, 96, 122, "Attention sink", "可以不看任何 token")}
    <rect x="396" y="46" width="10" height="44" rx="1" fill="none" stroke="var(--mlp)" stroke-dasharray="2 2" /><text x="401" y="101" text-anchor="middle" class="m" style:font-size="7px">sink</text>
    {#each [10, 16, 6, 4, 12] as h, k}<rect x={412 + k * 12} y={90 - h} width="9" height={h} fill={A} /><text x={416.5 + k * 12} y="101" text-anchor="middle" class="m" style:font-size="7px">t{k + 1}</text>{/each}
    <line x1="394" y1="90.5" x2="472" y2="90.5" stroke="var(--line)" />
  </Figure>

{:else if name === "cmp-linear-family"}
  <Figure tall viewBox="0 0 480 236" caption="方格是固定大小的狀態 $S$，每一列是一個維度，顏色越深代表新 token 進來時舊記憶留下越多。上排的方法都是「衰減後累加」：差別在衰減是固定的還是看輸入、整個 head 一個值還是每個維度不同。下排多了 delta rule：寫入前先擦掉同一個 key 原本存的值（橘框），所以能改寫記憶而不只是疊加">
    {#each LIN as [t, r, delta, forget, write], k}
      {@const [x, y] = at(k, 5, 96, 110)}
      {@render frame(x, y, 96, 110, t)}
      {#each Array(36) as _, c}<rect x={x + 27 + (c % 6) * 7} y={y + 24 + fl(c / 6) * 7} width="6" height="6" rx="1" fill={mix(A, 15 + 85 * r[fl(c / 6)])} />{/each}
      {#if delta}<rect x={x + 26.5 + 2 * 7} y={y + 23.5} width="7" height="42" fill={mix(M, 40)} fill-opacity=".8" stroke={M} stroke-width="1.4" />{/if}
      <text x={x + 48} y={y + 82} text-anchor="middle" class="m">忘：{forget}</text>
      <text x={x + 48} y={y + 96} text-anchor="middle" class="m">寫：{write}</text>
    {/each}
    {@render sw(10, 230, A, "留得多")}
    {@render sw(80, 230, mix(A, 35), "留得少")}
    {@render sw(150, 230, mix(M, 40), "delta rule：先擦掉再寫入", M)}
  </Figure>

{:else if name === "cmp-gen-methods"}
  <Figure tall viewBox="0 0 480 204" caption="每個面板是產生一段文字的過程。自回歸一步一個 token；speculative 和 MTP 一步可以確定好幾個；diffusion 同時猜所有位置，分幾步填完；looped 不改變產生方式，而是同一組 layer 重複跑；reasoning 在回答前先產生一段思考">
    {@render frame(0, 0, 160, 102, "自回歸", "一步一個 token")}
    {@render cells(28, 36, 6, 14, 14, 3, A)}
    {#each Array(6) as _, k}<text x={35 + k * 17} y="66" text-anchor="middle" class="m">{k + 1}</text>{/each}
    <text x="12" y="66" class="m">步</text>
    {@render frame(160, 0, 160, 102, "Speculative", "一步確定 4 個")}
    <text x="172" y="40" class="m">草稿</text>
    {#each Array(4) as _, k}<rect x={206 + k * 18} y="29" width="14" height="14" rx="2" fill="none" stroke="var(--edge)" stroke-dasharray="2 2" />{/each}
    <text x="172" y="70" class="m">驗證</text>
    {@render cells(206, 59, 4, 14, 14, 4, k => k < 3 ? mix(A, 45) : mix(M, 45), ["✓", "✓", "✓", "改"])}
    {@render frame(320, 0, 160, 102, "MTP", "一次預測後面 2 個")}
    <rect x="336" y="38" width="46" height="28" rx="4" class="b attn" /><text x="359" y="56" text-anchor="middle" class="m">模型</text>
    <path d="M 382 46 H 412" class="arr" /><rect x="414" y="34" width="34" height="16" rx="2" fill={mix(A, 45)} /><text x="431" y="45.5" text-anchor="middle" class="m">t+1</text>
    <path d="M 382 60 C 396 60 396 72 412 72" class="arr dash" /><rect x="414" y="64" width="34" height="16" rx="2" fill="none" stroke={M} /><text x="431" y="75.5" text-anchor="middle" class="m">t+2</text>
    <text x="451" y="75" class="m" style:font-size="7px">MTP 頭</text>
    {@render frame(0, 102, 160, 102, "Diffusion LM", "3 步填完 6 個")}
    {#each [[1, 4], [0, 1, 3, 4], [0, 1, 2, 3, 4, 5]] as filled, s}
      <text x="12" y={135 + s * 18} class="m">第 {s + 1} 步</text>
      {@render cells(52, 124 + s * 18, 6, 14, 14, 3, k => filled.includes(k) ? A : "var(--bg)", Array.from({ length: 6 }, (_, k) => filled.includes(k) ? "" : "?"))}
    {/each}
    {@render frame(160, 102, 160, 102, "Looped", "同一組 layer 跑 3 圈")}
    <path d="M 176 142 H 204" class="arr" />
    <rect x="206" y="128" width="66" height="28" rx="4" class="b attn" /><text x="239" y="146" text-anchor="middle" class="m">layer 1…k</text>
    <path d="M 272 142 H 300" class="arr" />
    <path d="M 262 156 C 262 176 216 176 216 158" class="arr" /><text x="239" y="182" text-anchor="middle" class="m">×3</text>
    {@render frame(320, 102, 160, 102, "Reasoning", "先想再答，輸出變長")}
    {@render cells(334, 140, 10, 10, 14, 2, k => k < 7 ? "var(--attn-3)" : A)}
    <text x="374" y="168" text-anchor="middle" class="m">思考</text><text x="434" y="168" text-anchor="middle" class="m">回答</text>
  </Figure>

{:else if name === "cmp-serving-tech"}
  <Figure tall viewBox="0 0 480 300" caption="每個技術處理的瓶頸不同，多半可以一起用：continuous batching 和 chunked prefill 處理排程；paged attention、prefix caching、KV offload、KV cache 量化處理 KV cache 的記憶體；FlashAttention 減少 attention 搬資料；PD 分離和 speculative decoding 處理 decode 的延遲">
    {@render frame(0, 0, 160, 100, "Continuous batching", "做完立刻補新請求")}
    {#each [[[0, 3], [3, 8]], [[0, 6], [6, 8]], [[0, 2], [2, 7], [7, 8]]] as segs, s}
      <text x="12" y={35 + s * 13} class="m" style:font-size="7px">位置{s + 1}</text>
      {#each segs as [a, b], k}<rect x={44 + a * 13} y={26 + s * 13} width={b * 13 - a * 13 - 1} height="11" rx="2" fill={mix([A, M, E][(s + k) % 3], 55)} />{/each}
    {/each}
    <text x="44" y="75" class="m" style:font-size="7px">時間 →</text>
    {@render frame(160, 0, 160, 100, "PagedAttention", "分頁存放，不必連續")}
    <text x="172" y="34" class="m">請求的 KV</text>
    {@render cells(172, 40, 3, 14, 14, 3, k => [A, M, E][k])}
    {#each Array(10) as _, c}<rect x={250 + (c % 5) * 13} y={28 + fl(c / 5) * 16} width="11" height="13" rx="2" fill={c === 3 ? A : c === 5 ? M : c === 9 ? E : [1, 6, 7].includes(c) ? "var(--line)" : "var(--bg)"} stroke="var(--edge)" stroke-width=".5" />{/each}
    <text x="250" y="72" class="m">GPU 記憶體</text>
    {#each [[179, 3], [196, 5], [213, 9]] as [lx, c]}<line x1={lx} y1="54" x2={255.5 + (c % 5) * 13} y2={41 + fl(c / 5) * 16} stroke="var(--edge)" stroke-width=".6" />{/each}
    {@render frame(320, 0, 160, 100, "FlashAttention", "分塊在 SRAM 算完")}
    <text x="332" y="34" class="m">HBM</text>
    {#each Array(16) as _, c}<rect x={332 + (c % 4) * 10} y={38 + fl(c / 4) * 10} width="9" height="9" fill={c === 6 ? A : "none"} stroke="var(--line)" stroke-dasharray={c === 6 ? null : "2 2"} />{/each}
    <path d="M 376 58 H 410" class="arr" />
    <rect x="412" y="46" width="56" height="32" rx="4" class="b attn" /><text x="440" y="60" text-anchor="middle" class="m">SRAM</text><text x="440" y="72" text-anchor="middle" class="m" style:font-size="7px">一次一塊</text>
    {@render frame(0, 100, 160, 100, "Chunked prefill", "長 prompt 切段穿插")}
    <text x="12" y="139" class="m">長 prompt</text>
    {#each [0, 2, 4] as s, k}<rect x={58 + s * 16} y="130" width="22" height="12" rx="2" fill={mix(A, 45)} /><text x={69 + s * 16} y="139" text-anchor="middle" class="m" style:font-size="7px">{k + 1}</text>{/each}
    <text x="12" y="160" class="m">decode</text>
    {#each Array(6) as _, s}<rect x={58 + s * 16} y="151" width="14" height="12" rx="2" fill={M} />{/each}
    {@render frame(160, 100, 160, 100, "Prefix caching", "相同開頭只算一次")}
    <text x="172" y="139" class="m">請求 1</text>
    <rect x="208" y="130" width="64" height="13" rx="2" fill={mix(A, 45)} /><text x="240" y="139.5" text-anchor="middle" class="m">system</text><rect x="274" y="130" width="30" height="13" rx="2" fill={M} />
    <text x="172" y="161" class="m">請求 2</text>
    <rect x="208" y="152" width="64" height="13" rx="2" fill={mix(A, 30)} stroke={A} stroke-dasharray="2 2" /><text x="240" y="161.5" text-anchor="middle" class="m">直接重用</text><rect x="274" y="152" width="30" height="13" rx="2" fill={E} />
    {@render frame(320, 100, 160, 100, "KV offload", "放不下的 KV 移出去")}
    <rect x="332" y="124" width="56" height="50" rx="4" class="b attn" /><text x="360" y="136" text-anchor="middle" class="m">GPU</text>
    {@render cells(338, 144, 3, 13, 13, 4, A)}
    <rect x="414" y="124" width="56" height="50" rx="4" class="b off" /><text x="442" y="136" text-anchor="middle" class="m">CPU / SSD</text>
    {@render cells(420, 144, 3, 13, 13, 4, mix(A, 45))}
    <path d="M 389 146 H 412" class="arr" /><path d="M 412 162 H 389" class="arr" />
    {@render frame(0, 200, 160, 100, "PD 分離", "兩個階段分開機器")}
    <rect x="12" y="232" width="52" height="30" rx="4" class="b attn" /><text x="38" y="251" text-anchor="middle" class="m">Prefill</text>
    <path d="M 64 247 H 94" class="arr" /><text x="79" y="241" text-anchor="middle" class="m">KV</text>
    <rect x="96" y="232" width="52" height="30" rx="4" class="b mlp" /><text x="122" y="251" text-anchor="middle" class="m">Decode</text>
    {@render frame(160, 200, 160, 100, "KV cache 量化", "同樣記憶體存更多 token")}
    {#each [[16, 14], [8, 7], [4, 3.5]] as [b, w], s}
      <text x="172" y={238 + s * 16} class="m">{b}-bit</text>
      {@render cells(210, 229 + s * 16, 6, w, 11, 1.5, A)}
    {/each}
    {@render frame(320, 200, 160, 100, "Speculative", "小模型猜，大模型驗證")}
    <rect x="332" y="228" width="42" height="15" rx="3" class="b off" /><text x="353" y="239" text-anchor="middle" class="m">小模型</text>
    {#each Array(4) as _, k}<rect x={384 + k * 18} y="228" width="14" height="15" rx="2" fill="none" stroke="var(--edge)" stroke-dasharray="2 2" />{/each}
    <rect x="332" y="252" width="42" height="15" rx="3" class="b attn" /><text x="353" y="263" text-anchor="middle" class="m">大模型</text>
    {@render cells(384, 252, 4, 14, 15, 4, k => k < 3 ? mix(A, 45) : mix(M, 45), ["✓", "✓", "✓", "✗"])}
  </Figure>

{:else if name === "cmp-parallelism"}
  <Figure tall viewBox="0 0 480 130" caption="每個面板是兩張卡各自存什麼：上面 4 條是模型的層（EP 的第 2、4 層是 4 個 expert），下面是資料。實心是這張卡負責的部分，虛線是不在這張卡上。DP 每張卡拿不同的樣本，CP 則是把同一條序列切開">
    {#each PAR as p, k}
      {@const x = k * 96}
      {@render frame(x, 0, 96, 130, p.t, p.sub)}
      {#each [0, 1] as g}
        {@const gx = x + 8 + g * 42}
        <rect x={gx} y="24" width="38" height="82" rx="4" fill="none" stroke={G[g]} />
        <text x={gx + 19} y="35" text-anchor="middle" class="m" style:font-size="7px">GPU {g}</text>
        {#each Array(4) as _, l}
          {@const s = p.layer(g, l)}
          {@const ly = 40 + l * 11}
          {#if s === "experts"}
            {#each Array(4) as _, e}<rect x={gx + 5 + e * 7.25} y={ly} width="6" height="8" rx="1" fill={fl(e / 2) === g ? G[g] : "none"} stroke={fl(e / 2) === g ? "none" : "var(--edge)"} stroke-dasharray="1.5 1.5" stroke-width=".6" />{/each}
          {:else}
            <rect x={gx + 5} y={ly} width="28" height="8" rx="1" fill="none" stroke="var(--edge)" stroke-dasharray="1.5 1.5" stroke-width=".6" />
            {#if s !== "none"}<rect x={gx + 5 + (s === "R" ? 14 : 0)} y={ly} width={s === "full" ? 28 : 14} height="8" rx="1" fill={G[g]} />{/if}
          {/if}
        {/each}
        {#if p.data === "seq"}
          <rect x={gx + 5} y="91" width="28" height="7" rx="1" fill="none" stroke="var(--edge)" stroke-dasharray="1.5 1.5" stroke-width=".6" />
          <rect x={gx + 5 + g * 14} y="91" width="14" height="7" rx="1" fill={G[g]} fill-opacity=".55" />
        {:else}
          {#each Array(4) as _, d}<rect x={gx + 5 + d * 7.5} y="91" width="6" height="7" rx="1" fill={p.own(g, d) ? G[g] : "none"} fill-opacity=".55" stroke={p.own(g, d) ? "none" : "var(--edge)"} stroke-dasharray="1.5 1.5" stroke-width=".6" />{/each}
        {/if}
      {/each}
    {/each}
  </Figure>

{:else if name === "cmp-train-stages"}
  <Figure tall viewBox="0 0 480 204" caption="每個階段的訓練訊號從哪裡來：預訓練和 SFT 都是預測下一個 token（SFT 只對回答算）；RLHF 用 reward model 打分數；DPO 直接用好壞配對；GRPO 讓一組回答互相比較；蒸餾則是學 teacher 給的整個機率分布">
    {@render frame(0, 0, 160, 102, "預訓練", "每個位置都預測下一個")}
    {@render cells(26, 30, 6, 14, 14, 3, mix(M, 45), ["天", "氣", "很", "好", "，", "我"])}
    {#each Array(6) as _, k}<path d="M {33 + k * 17} 60 V 46" class="arr" />{/each}
    {@render cells(26, 60, 6, 14, 14, 3, "var(--panel)", ["今", "天", "氣", "很", "好", "，"])}
    {@render frame(160, 0, 160, 102, "SFT", "只對回答算 loss")}
    {@render cells(178, 40, 3, 14, 14, 3, "var(--bg)", ["問", "問", "問"])}
    {@render cells(232, 40, 4, 14, 14, 3, mix(M, 45), ["答", "答", "答", "答"])}
    <line x1="232" y1="62" x2="297" y2="62" stroke={M} stroke-width="2" /><text x="264" y="76" text-anchor="middle" class="m">算 loss</text><text x="203" y="76" text-anchor="middle" class="m">不算</text>
    {@render frame(320, 0, 160, 102, "RLHF（PPO）", "另外訓練 reward model")}
    <rect x="330" y="32" width="40" height="18" rx="3" class="b attn" /><text x="350" y="44.5" text-anchor="middle" class="m">policy</text>
    <path d="M 370 41 H 384" class="arr" /><text x="398" y="44.5" text-anchor="middle" class="m">回答</text><path d="M 412 41 H 424" class="arr" />
    <rect x="426" y="32" width="44" height="18" rx="3" class="b norm" /><text x="448" y="44.5" text-anchor="middle" class="m">reward</text>
    <path d="M 448 50 V 66 H 350 V 52" class="arr" /><text x="399" y="78" text-anchor="middle" class="m">分數 → 更新 policy</text>
    {@render frame(0, 102, 160, 102, "DPO", "不需要 reward model")}
    <text x="14" y="140" class="m">好回答</text><rect x="54" y="130" width="60" height="12" rx="2" fill={A} /><text x="122" y="140" class="m">機率 ↑</text>
    <text x="14" y="166" class="m">壞回答</text><rect x="54" y="156" width="60" height="12" rx="2" class="b off" /><text x="122" y="166" class="m">機率 ↓</text>
    {@render frame(160, 102, 160, 102, "GRPO", "和同組平均（0.5）比")}
    {@render cells(184, 128, 4, 24, 14, 6, "var(--panel)", ["答 1", "答 2", "答 3", "答 4"])}
    {#each [1, 0, 1, 0] as s, k}<text x={196 + k * 30} y="160" text-anchor="middle" class="m">{s} 分</text><text x={196 + k * 30} y="176" text-anchor="middle" font-weight="600" fill={s ? A : "var(--muted)"}>{s ? "+" : "−"}</text>{/each}
    {@render frame(320, 102, 160, 102, "蒸餾", "學 teacher 的整個分布")}
    {#each [[340, "teacher", E], [408, "student", A]] as [bx, l, c]}
      {#each [6, 22, 12, 4, 8] as h, k}<rect x={bx + k * 10} y={170 - h} width="8" height={h} fill={c} fill-opacity={c === A ? .7 : 1} />{/each}
      <text x={bx + 24} y="182" text-anchor="middle" class="m">{l}</text>
    {/each}
    <path d="M 392 154 H 404" class="arr" />
  </Figure>

{:else if name === "cmp-finetune"}
  <Figure tall viewBox="0 0 480 126" caption="橘色是要訓練的參數，灰色是凍結不動的原始權重。QLoRA 把凍結的權重存成 4-bit（NF4）；DoRA 另外學每一欄的長度 $m$；aLoRA 在觸發之後的 token 才套用 adapter，前面的 KV cache 和原始模型共用">
    {#each [["全量微調", "全部都訓練"], ["LoRA", "只訓練 A、B"], ["QLoRA", "W₀ 存成 4-bit"], ["DoRA", "再加上長度 m"], ["aLoRA", "觸發後才套用"]] as [t, sub], k}
      {@const x = k * 96}
      {@render frame(x, 0, 96, 112, t, sub)}
      {#if k < 4}
        <rect x={x + 14} y="32" width="44" height="44" rx="3" class={k === 0 ? "b mlp" : "b off"} />
        <text x={x + 36} y="58" text-anchor="middle" class="m">{k === 0 ? "W" : "W₀"}</text>
        {#if k === 2}{#each [1, 2, 3] as l}<line x1={x + 14 + l * 11} y1="32" x2={x + 14 + l * 11} y2="76" stroke="var(--line)" /><line x1={x + 14} y1={32 + l * 11} x2={x + 58} y2={32 + l * 11} stroke="var(--line)" />{/each}<text x={x + 36} y="70" text-anchor="middle" class="m" style:font-size="7px">4-bit</text>{/if}
        {#if k === 3}<rect x={x + 14} y="25" width="44" height="5" rx="1" class="b mlp" /><text x={x + 62} y="30" class="m" style:font-size="7px">m</text>{/if}
        {#if k > 0}
          <rect x={x + 64} y="34" width="18" height="16" rx="2" class="b mlp" /><text x={x + 73} y="45.5" text-anchor="middle" class="m">A</text>
          <rect x={x + 64} y="58" width="18" height="16" rx="2" class="b mlp" /><text x={x + 73} y="69.5" text-anchor="middle" class="m">B</text>
        {/if}
      {:else}
        {@render cells(x + 10, 40, 4, 9, 14, 2, "var(--line)")}
        <path d="M {x + 55} 36 V 58" stroke={M} stroke-width="1.5" />
        {@render cells(x + 58, 40, 3, 9, 14, 2, M)}
        <text x={x + 30} y="70" text-anchor="middle" class="m" style:font-size="7px">原模型</text>
        <text x={x + 72} y="70" text-anchor="middle" class="m" style:font-size="7px">adapter</text>
        <text x={x + 55} y="32" text-anchor="middle" class="m" style:font-size="7px">觸發</text>
      {/if}
    {/each}
    {@render sw(4, 123, M, "訓練")}
    {@render sw(54, 123, "var(--line)", "凍結")}
  </Figure>

{:else if name === "cmp-quant-methods"}
  <Figure tall viewBox="0 0 480 320" caption="GPTQ、AWQ、LLM.int8()、SmoothQuant、QAT 是怎麼決定量化後的值（GPTQ、AWQ、SmoothQuant 需要校正資料，QAT 要重新訓練）；NF4、FP8、MXFP4、NVFP4 和 GGUF 的格式是存成什麼樣子：多少個權重共用一個 scale、scale 本身用什麼精度。">
    <!-- GPTQ -->
    {@render frame(0, 0, 120, 100, "GPTQ", "逐欄量化，誤差補給後面")}
    {#each Array(24) as _, c}<rect x={26 + (c % 6) * 11} y={28 + fl(c / 6) * 11} width="10" height="10" rx="1" fill={c % 6 < 2 ? mix(M, 45) : c % 6 === 2 ? A : mix("var(--edge)", 30)} />{/each}
    <path d="M 52 76 C 60 83 80 83 88 76" class="arr" />
    <!-- AWQ -->
    {@render frame(120, 0, 120, 100, "AWQ", "重要的通道先放大")}
    {#each [10, 12, 9, 28, 11, 10] as h, k}<rect x={140 + k * 14} y={72 - h} width="10" height={h} fill={k === 3 ? A : "var(--edge)"} fill-opacity={k === 3 ? 1 : .45} />{/each}
    <text x="187" y="40" class="m">×s</text><line x1="136" y1="72.5" x2="226" y2="72.5" stroke="var(--line)" />
    <!-- bnb int8 -->
    {@render frame(240, 0, 120, 100, "LLM.int8()", "outlier 欄位留 16-bit")}
    {#each Array(24) as _, c}<rect x={266 + (c % 6) * 11} y={28 + fl(c / 6) * 11} width="10" height="10" rx="1" fill={c % 6 === 2 ? A : mix(M, 45)} />{/each}
    
    <!-- NF4 -->
    {@render frame(360, 0, 120, 100, "NF4", "等級照常態分布排")}
    <path d={bell(420, 46)} transform="translate(0 70)" fill="none" stroke="var(--edge)" stroke-opacity=".6" />
    {#each NF4 as v}<line x1={420 + v * 46} y1="64" x2={420 + v * 46} y2="76" stroke={M} stroke-width="1.4" />{/each}
    <line x1="372" y1="70" x2="468" y2="70" stroke="var(--line)" />
    <!-- FP8 -->
    {@render frame(0, 100, 120, 100, "FP8", "E4M3：1 + 4 + 3 bit")}
    {@render cells(16, 136, 8, 10, 14, 1, k => mix(k === 0 ? "var(--rope)" : k < 5 ? A : M, 45), ["S", "E", "E", "E", "E", "M", "M", "M"])}
    <text x="21" y="166" text-anchor="middle" class="m" style:font-size="7px">符號</text><text x="43" y="166" text-anchor="middle" class="m" style:font-size="7px">指數</text><text x="82" y="166" text-anchor="middle" class="m" style:font-size="7px">尾數</text>
    <!-- SmoothQuant -->
    {@render frame(120, 100, 120, 100, "SmoothQuant", "outlier 移到權重")}
    {#each [[134, [5, 6, 28, 5, 6], "X"], [190, [8, 8, 12, 8, 8], "X / s"]] as [bx, hs, l]}
      {#each hs as h, k}<rect x={bx + k * 8} y={160 - h} width="6" height={h} fill={h > 20 ? A : "var(--edge)"} fill-opacity={h > 20 ? 1 : .5} />{/each}
      <text x={bx + 19} y="172" text-anchor="middle" class="m">{l}</text>
    {/each}
    <path d="M 176 146 H 186" class="arr" /><text x="208" y="134" text-anchor="middle" class="m" style:font-size="7px">W × s</text>
    <!-- MXFP4 / NVFP4 / GGUF legacy -->
    {#each [[6, "MXFP4", "32 個共用 2 的冪次 scale", "2ᵉ", null], [7, "NVFP4", "16 個一組 FP8 scale", "FP8", "FP32"], [8, "Q4_0 / Q8_0", "32 個一組 16-bit scale", "d", null]] as [k, t, sub, s, s2]}
      {@const [x, y] = at(k, 4, 120, 100)}
      {@render frame(x, y, 120, 100, t, sub)}
      {@render cells(x + 10, y + 40, k === 7 ? 8 : 12, k === 7 ? 8.5 : 5.5, 16, 1, mix(M, 45))}
      <rect x={x + 88} y={y + 40} width="20" height="16" rx="2" fill={mix(M, 70)} /><text x={x + 98} y={y + 51} text-anchor="middle" class="m" style:font-size="7px">{s}</text>
      {#if s2}<rect x={x + 88} y={y + 62} width="20" height="12" rx="2" fill="none" stroke={M} /><text x={x + 98} y={y + 71} text-anchor="middle" class="m" style:font-size="6.5px">{s2}</text><text x={x + 84} y={y + 71} text-anchor="end" class="m" style:font-size="7px">整個 tensor</text>{/if}
    {/each}
    <g transform="translate(120 0)">
    <!-- K-quant -->
    {@render frame(0, 200, 120, 100, "K-quant", "256 個一組，內含小 block")}
    {#each Array(8) as _, b}<rect x={10 + b * 10} y="240" width="9" height="16" rx="1" fill={mix(M, 45)} /><rect x={10 + b * 10} y="234" width="9" height="4" fill={A} />{/each}
    <rect x="92" y="236" width="18" height="20" rx="2" fill={mix(M, 70)} /><text x="101" y="249" text-anchor="middle" class="m" style:font-size="7px">d</text>
    <text x="10" y="230" class="m" style:font-size="7px">每個小 block 的 scale</text>
    <!-- I-quant -->
    {@render frame(120, 200, 120, 100, "I-quant", "8 個一起查碼本")}
    {@render cells(132, 238, 8, 5, 14, 1, mix(M, 45))}
    <path d="M 182 245 H 194" class="arr" />
    {#each Array(20) as _, c}<circle cx={202 + (c % 5) * 7} cy={232 + fl(c / 5) * 7} r={c === 12 ? 2.6 : 1.4} fill={c === 12 ? M : "var(--edge)"} />{/each}
    <text x="198" y="270" text-anchor="middle" class="m" style:font-size="7px">碼本（lattice）</text>
    <!-- QAT -->
    {@render frame(240, 200, 120, 100, "QAT", "訓練時就模擬量化")}
    <rect x="254" y="232" width="44" height="18" rx="3" class="b mlp" /><text x="276" y="244.5" text-anchor="middle" class="m">假量化</text>
    <path d="M 298 241 H 314" class="arr" /><rect x="316" y="232" width="30" height="18" rx="3" class="b" /><text x="331" y="244.5" text-anchor="middle" class="m">loss</text>
    <path d="M 331 250 V 264 H 276 V 252" class="arr dash" /><text x="304" y="276" text-anchor="middle" class="m" style:font-size="7px">梯度直接穿過（STE）</text>
    </g>
    {@render sw(10, 314, mix(M, 45), "量化後的值")}
    {@render sw(120, 314, M, "scale（額外存）")}
    {@render sw(250, 314, A, "特別處理的部分")}
  </Figure>

{:else if name === "cmp-vlm-connect"}
  <Figure tall viewBox="0 0 480 204" caption="左邊是影像 encoder 輸出的 16 個 patch，右邊是語言模型實際讀到的影像 token。前四種都把影像 token 放進輸入序列，差在數量；cross-attention 不佔序列，改在部分層額外讀影像；early fusion 把影像也切成離散 token，和文字放在同一段序列">
    {#each [["MLP projector", "每個 patch 一個 token", 16, "MLP", false], ["Pixel shuffle", "相鄰 4 個接成 1 個", 4, "接起來", true], ["Patch merger", "2×2 合併後投影", 4, "MLP", true], ["Resampler", "固定數量的 query", 4, "q", false]] as [t, sub, n, op, grp], k}
      {@const [x, y] = at(k, 3, 160, 102)}
      {@render frame(x, y, 160, 102, t, sub)}
      {#each Array(16) as _, c}<rect x={x + 14 + (c % 4) * 8} y={y + 30 + fl(c / 4) * 8} width="7" height="7" rx="1" fill={E} fill-opacity={grp ? [1, .55][(fl((c % 4) / 2) + fl(fl(c / 4) / 2)) % 2] : .8} />{/each}
      {#if grp}{#each [0, 1, 2, 3] as q}<rect x={x + 13.5 + (q % 2) * 16} y={y + 29.5 + fl(q / 2) * 16} width="16" height="16" rx="2" fill="none" stroke="var(--edge)" />{/each}{/if}
      {#if op === "q"}
        {#each Array(4) as _, j}<circle cx={x + 72} cy={y + 34 + j * 8} r="3.2" class="b norm" />{#each [0, 2] as r}<line x1={x + 46} y1={y + 33 + r * 8} x2={x + 68.8} y2={y + 34 + j * 8} stroke="var(--edge)" stroke-width=".4" />{/each}{/each}
        <text x={x + 72} y={y + 72} text-anchor="middle" class="m" style:font-size="7px">query</text>
      {:else}
        <rect x={x + 54} y={y + 38} width="34" height="16" rx="3" class="b" /><text x={x + 71} y={y + 49.5} text-anchor="middle" class="m">{op}</text>
      {/if}
      <path d="M {x + 90} {y + 46} H {x + 102}" class="arr" />
      {#each Array(n) as _, c}<rect x={x + 106 + (n > 4 ? (c % 8) * 6 : c * 11)} y={y + (n > 4 ? 38 + fl(c / 8) * 8 : 40)} width={n > 4 ? 5 : 9} height={n > 4 ? 7 : 12} rx="1" fill={E} />{/each}
      <text x={x + 128} y={y + 70} text-anchor="middle" class="m">{n} 個 token</text>
    {/each}
    {@render frame(160, 102, 160, 102, "Cross-attention", "影像不放進序列")}
    {#each Array(9) as _, c}<rect x={176 + (c % 3) * 8} y={130 + fl(c / 3) * 8} width="7" height="7" rx="1" fill={E} fill-opacity=".8" />{/each}
    <text x="188" y="162" text-anchor="middle" class="m" style:font-size="7px">影像特徵</text>
    <rect x="218" y="132" width="92" height="12" rx="2" class="b attn" /><text x="264" y="141" text-anchor="middle" class="m" style:font-size="7px">cross-attn 層</text>
    <path d="M 201 138 H 216" class="arr" />
    {@render cells(222, 158, 6, 12, 12, 3, mix(A, 45), Array(6).fill("文"))}
    <path d="M 264 156 V 146" class="arr" />
    {@render frame(320, 102, 160, 102, "Early fusion", "影像也切成離散 token")}
    {#each Array(9) as _, c}<rect x={334 + (c % 3) * 8} y={126 + fl(c / 3) * 8} width="7" height="7" rx="1" fill={E} fill-opacity=".8" />{/each}
    <path d="M 360 136 H 372" class="arr" /><text x="376" y="139" class="m" style:font-size="7px">VQ 轉成碼本編號</text>
    {@render cells(334, 160, 9, 14, 13, 1.5, k => k >= 2 && k <= 5 ? mix(E, 55) : mix(A, 45), ["文", "文", "影", "影", "影", "影", "文", "文", "文"])}
  </Figure>
{/if}
