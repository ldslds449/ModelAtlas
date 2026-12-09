<!-- Compressed attention：一組 token 怎麼壓成一項、讀摘要或讀原文、1M context 要讀多少 -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  let { name } = $props();

  // 圖 1：4 個 token 依 gate 分數加權合併
  const toks = [["一", .08], ["隻", .12], ["黑", .22], ["貓", .58]];

  // 圖 2：24 個舊 token、6 個區塊，索引挑中第 1、4 塊
  const X = 56, c = 8, OLD = 24, pick = new Set([1, 4]);

  // 圖 3：1M context，每層每個 query 要存 / 要讀的 KV 項目（對數刻度）
  const rows = [
    { lab: "Full attention", store: 1048576, read: 1048576 },
    { lab: "CSA（4:1）", store: 262144 + 128, read: 512 + 128 },
    { lab: "HCA（128:1）", store: 8192 + 128, read: 8192 + 128 },
    { lab: "HY4 壓縮索引", store: 1048576, read: 2048 },
  ];
  const LX = 112, LW = 184, lg = v => (Math.log10(v) - 2) / 4 * LW;   // 10² … 10⁶
  const fmt = v => v >= 1e6 ? (v / 1048576).toFixed(0) + "M" : v >= 1e4 ? Math.round(v / 1024) + "K" : v.toLocaleString("en-US");
</script>

{#if name === "cmp-pool"}
  <Figure title="4 個 token 壓成 1 項：不是平均，而是加權" viewBox="0 0 320 150"
    caption={"每個 token 先算一個 gate 分數，再加上「它是這組第幾個」的位置偏差 $b$，在組內做 softmax 得到權重，最後把 4 個 KV 加權相加。權重是學出來的：這組裡「貓」最重要，就分到最多，摘要比單純平均清楚"}>
    <text x="96" y="12" text-anchor="middle" class="m">同一組的 4 個 token</text>
    {#each toks as [t, w], i}
      <rect x={16 + i * 42} y="18" width="34" height="22" rx="3" class="b emb" />
      <text x={33 + i * 42} y="33" text-anchor="middle">{t}</text>
      <rect x={21 + i * 42} y={108 - w * 80} width="24" height={w * 80} rx="2" class="mlp" />
      <text x={33 + i * 42} y="120" text-anchor="middle" class="m">{w.toFixed(2)}</text>
    {/each}
    <line x1="12" y1="108" x2="180" y2="108" class="ln" stroke-opacity=".5" />
    <text x="96" y="136" text-anchor="middle" class="m">權重 = softmax（gate 分數 + 位置偏差）</text>
    <path class="arr" d="M 186 74 H 212" />
    <rect x="214" y="58" width="96" height="32" rx="4" class="b attn" />
    <text x="262" y="78" text-anchor="middle">1 個壓縮 KV</text>
    <Tex x={262} y={112} anchor="middle" tex={"c=\\sum_{t=1}^{4} w_t\\,v_t"} />
  </Figure>

{:else if name === "cmp-read"}
  <Figure title="挑中區塊之後：讀摘要，還是讀原文" viewBox="0 0 320 150"
    caption="兩種做法都先用壓縮過的 key 替區塊打分數、挑出最相關的幾塊（橘色）。DeepSeek V4 的 CSA 直接讀那幾塊的摘要，再加上最近的視窗；HY4 的壓縮 key 只拿來挑區塊，attention 讀的是區塊裡的原始 token，細節不會因為壓縮而流失，但 KV cache 仍要存完整的原文">
    <text x="4" y="12">CSA：讀區塊的摘要</text>
    <text x="4" y="37" class="m">摘要</text>
    {#each Array(OLD / 4) as _, b}<rect x={X + b * 4 * c} y="26" width={4 * c - 2} height="14" rx="3" class={pick.has(b) ? "b mlp" : "b off"} />{/each}
    {#each Array(8) as _, i}<rect x={X + (OLD + i) * c + 4} y="26" width={c - 2} height="14" rx="1.5" class="b attn" />{/each}
    <text x={X + (OLD + 4) * c + 4} y="54" text-anchor="middle" class="m">近期視窗</text>

    <text x="4" y="74">HY4：用摘要挑，讀原文</text>
    <text x="4" y="93" class="m">索引 key</text>
    {#each Array(OLD / 4) as _, b}<rect x={X + b * 4 * c} y="84" width={4 * c - 2} height="10" rx="2.5" class={pick.has(b) ? "b mlp" : "b off"} />{/each}
    {#each [...pick] as b}<path class="arr" d="M {X + b * 4 * c + 15} 95 V 104" />{/each}
    <text x="4" y="118" class="m">原始 token</text>
    {#each Array(OLD) as _, i}<rect x={X + i * c} y="108" width={c - 2} height="14" rx="1.5" class={pick.has(Math.floor(i / 4)) ? "b mlp" : "b off"} />{/each}
    <text x={X + OLD * c / 2} y="140" text-anchor="middle" class="m">較早的 token（每 4 個一塊）</text>
  </Figure>

{:else if name === "cmp-cost"}
  <Figure title="1M token 的長文，每層要存多少、讀多少" viewBox="0 0 320 178"
    caption="以 1,048,576 個 token 的 context 為例，數一層裡每個 query 面對的 KV 項目（橫軸是對數刻度，每格差 10 倍）。CSA 存四分之一，只讀索引挑中的 512 項加上最近 128 個 token；HCA 壓得最狠，但每個 query 要讀完全部摘要；HY4 存完整原文，只讀 2,048 個挑中的 token。實際的位元組數還要乘上每一項的寬度">
    {#each [2, 3, 4, 5, 6] as p}
      <line x1={LX + (p - 2) / 4 * LW} y1="16" x2={LX + (p - 2) / 4 * LW} y2="138" class="ln dash" stroke-opacity=".3" />
      <Tex x={LX + (p - 2) / 4 * LW} y={152} anchor="middle" tex={`10^{${p}}`} />
    {/each}
    {#each rows as r, i}
      <text x="4" y={30 + i * 30}>{r.lab}</text>
      <rect x={LX} y={20 + i * 30} width={lg(r.store)} height="8" rx="1.5" class="emb" />
      <rect x={LX} y={30 + i * 30} width={lg(r.read)} height="8" rx="1.5" class="mlp" />
      <text x={LX + lg(r.store) + 3} y={27 + i * 30} class="m">{fmt(r.store)}</text>
      <text x={LX + lg(r.read) + 3} y={37 + i * 30} class="m">{fmt(r.read)}</text>
    {/each}
    <rect x="4" y="166" width="8" height="6" class="emb" /><text x="15" y="172" class="m">存在 KV cache</text>
    <rect x="80" y="166" width="8" height="6" class="mlp" /><text x="91" y="172" class="m">每個 query 讀</text>
  </Figure>
{/if}
