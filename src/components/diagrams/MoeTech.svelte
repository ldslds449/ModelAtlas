<!-- MoE 新技術：路由（expert choice、hash、動態 k、無 router）、結構（異質、跨層共用、PEER、attention MoE、MoD）、執行（ScMoE、Head Parallel、EPLB、offload）、壓縮與訓練 -->
<script>
  import Figure from "./Figure.svelte";
  let { name } = $props();
  const range = n => Array.from({ length: n }, (_, i) => i);
  // expert choice：6 個 token × 3 個 expert 的分數
  const S = [[9, 2, 1], [8, 3, 4], [7, 6, 2], [2, 8, 3], [1, 2, 7], [3, 1, 2]];
  const byTok = S.map(r => r.indexOf(Math.max(...r)));
  const byExp = range(3).map(e => new Set(S.map((r, t) => [r[e], t]).sort((a, b) => b[0] - a[0]).slice(0, 2).map(x => x[1])));
  // capacity：每個 expert 收到的 token 數，上限 4
  const got = [6, 4, 2, 3];
  // pruning：每個 expert 的貢獻
  const sal = [.9, .12, .7, .5, .08, .8, .2, .6];
  const eBits = [8, 4, 6, 2, 8, 2, 4, 2];
</script>

{#snippet box(x, y, w, h, cls, t, sub = "")}
  <rect {x} {y} width={w} height={h} rx="4" class={cls} />
  <text x={x + w / 2} y={y + h / 2 + (sub ? -1 : 4)} text-anchor="middle">{t}</text>
  {#if sub}<text x={x + w / 2} y={y + h / 2 + 11} text-anchor="middle" class="m">{sub}</text>{/if}
{/snippet}
{#snippet cell(x, y, w, h, cls, t = "")}
  <rect {x} {y} width={w} height={h} rx="2" class={cls} />
  {#if t !== ""}<text x={x + w / 2} y={y + h / 2 + 3.2} text-anchor="middle" class="m">{t}</text>{/if}
{/snippet}

{#if name === "expert-choice"}
  <Figure title="同一張分數表，換個方向選" viewBox="0 0 320 150" caption="6 個 token、3 個 expert 的分數。左邊每個 token 選最高的 expert，結果 expert 1 要處理 4 個、expert 3 只有 1 個。右邊每個 expert 固定挑 2 個 token，負載完全一樣，但有的 token 沒被選到（最後一列）">
    {#each [["token 選 expert", 40], ["expert 選 token", 204]] as [lab, x0], m}
      <text x={x0 + 42} y="12" text-anchor="middle">{lab}</text>
      {#each range(3) as e}<text x={x0 + 13 + e * 29} y="26" text-anchor="middle" class="m">E{e + 1}</text>{/each}
      {#each S as r, t}<text x={x0 - 8} y={41 + t * 16} text-anchor="end" class="m">t{t + 1}</text>{#each r as v, e}{@render cell(x0 + e * 29, 30 + t * 16, 26, 14, (m ? byExp[e].has(t) : byTok[t] === e) ? "b mlp" : "b off", v)}{/each}{/each}
      {#each range(3) as e}<text x={x0 + 13 + e * 29} y="138" text-anchor="middle" class="m">{m ? 2 : byTok.filter(x => x === e).length} 個</text>{/each}
    {/each}
    <line x1="160" y1="20" x2="160" y2="140" stroke="var(--line)" />
  </Figure>
{:else if name === "hash-routing"}
  <Figure title="查表，或解一個分配問題" viewBox="0 0 320 124" caption="左邊 Hash Layer：token 的編號直接對到固定的 expert，不用學。右邊 BASE Layer：在每個 expert 都收到 2 個 token 的條件下，找總分最高的配對">
    <text x="74" y="12" text-anchor="middle">Hash：查表</text><text x="238" y="12" text-anchor="middle">BASE：平均指派</text>
    {#each [["貓", 1], ["跑", 0], ["的", 2], ["貓", 1]] as [t, e], i}{@render cell(12, 24 + i * 23, 30, 17, "b", t)}<path d="M 44 {32 + i * 23} L 98 {38 + e * 30}" class="arr" />{/each}
    {#each range(3) as e}{@render cell(102, 28 + e * 30, 40, 20, "b mlp", "E" + (e + 1))}{/each}
    {#each [0, 0, 1, 1, 2, 2] as e, i}{@render cell(178, 21 + i * 16, 26, 13, "b", "t" + (i + 1))}<path d="M 206 {27 + i * 16} L 260 {38 + e * 30}" class="arr" />{/each}
    {#each range(3) as e}{@render cell(264, 28 + e * 30, 46, 20, "b mlp", "E" + (e + 1) + "：2 個")}{/each}
  </Figure>
{:else if name === "moe-capacity"}
  <Figure title="固定的位置：多的被丟，少的浪費" viewBox="0 -10 320 132" caption="每個 expert 固定 4 個位置（虛線框）。expert 1 收到 6 個 token，多的 2 個（紅）不經過 expert；expert 3 只有 2 個，空位照樣要計算。dropless 的做法是收到幾個就算幾個">
    {#each got as n, e}
      {#each range(4) as i}<rect x={30 + e * 74} y={84 - i * 17} width="44" height="15" rx="2" class="b off dash" />{/each}
      {#each range(n) as i}{#if i < 4}<rect x={30 + e * 74} y={84 - i * 17} width="44" height="15" rx="2" class="b mlp" />{:else}<rect x={30 + e * 74} y={84 - i * 17 - 3} width="44" height="15" rx="2" fill="none" stroke="var(--err)" stroke-width="1.3" /><text x={52 + e * 74} y={92 - i * 17} text-anchor="middle" class="m">丟棄</text>{/if}{/each}
      <text x={52 + e * 74} y="114" text-anchor="middle" class="m">expert {e + 1}：{n}</text>
    {/each}
    <line x1="22" y1="31.5" x2="308" y2="31.5" stroke="var(--edge)" /><text x="308" y="26" text-anchor="end" class="m">capacity = 4</text>
  </Figure>
{:else if name === "router-z-loss"}
  <Figure title="相對高低一樣，數字不准一直變大" viewBox="0 0 320 120" caption="左右兩組 logits 的差距相同，softmax 的結果也相同，所以一般的 loss 不會阻止右邊的情況。但數字太大時低精度會算不準。z-loss 對右邊的懲罰大很多，把 logits 拉回左邊">
    {#each [[[2, 1, 0], 40, "z-loss 小"], [[62, 61, 60], 196, "z-loss 很大"]] as [z, x0, lab], g}
      {#each z as v, i}<rect x={x0 + i * 32} y={80 - 6 - v * (g ? .95 : 6)} width="22" height={6 + v * (g ? .95 : 6)} fill={g ? "var(--mlp)" : "var(--attn)"} /><text x={x0 + 11 + i * 32} y="93" text-anchor="middle" class="m">{v}</text>{/each}
      <line x1={x0 - 8} y1="80.5" x2={x0 + 94} y2="80.5" class="ln" /><text x={x0 + 43} y="110" text-anchor="middle" class="m">{lab}</text>
    {/each}
    <path d="M 184 50 H 142" class="arr" /><text x="163" y="42" text-anchor="middle" class="m">拉回</text>
  </Figure>
{:else if name === "soft-moe"}
  <Figure title="不做選擇，改成依比例混合" viewBox="0 0 320 132" caption="Soft MoE：4 個 token 依不同的比例混成 3 個 slot（線越粗佔越多），每個 expert 只處理自己的 slot，再依權重分回每個 token。沒有 token 被丟掉，每個 expert 的工作量都一樣">
    {#each range(4) as t}{@render cell(12, 14 + t * 27, 34, 18, "b", "t" + (t + 1))}{@render cell(276, 14 + t * 27, 34, 18, "b", "t" + (t + 1) + "′")}{/each}
    {#each range(3) as s}
      {#each range(4) as t}{@const w = [[2.6, 1.6, .5, .5], [.5, .6, 2.8, 1], [.6, 1, .6, 2.6]][s][t]}<line x1="46" y1={23 + t * 27} x2="104" y2={29 + s * 36} stroke="var(--attn)" stroke-width={w} stroke-opacity=".7" /><line x1="218" y1={29 + s * 36} x2="276" y2={23 + t * 27} stroke="var(--attn)" stroke-width={w} stroke-opacity=".7" />{/each}
      {@render cell(104, 19 + s * 36, 40, 20, "b attn", "slot " + (s + 1))}<path d="M 146 {29 + s * 36} H 164" class="arr" />{@render cell(168, 19 + s * 36, 50, 20, "b mlp", "expert " + (s + 1))}
    {/each}
  </Figure>
{:else if name === "dynamic-k"}
  <Figure title="簡單的 token 少算，困難的多算" viewBox="0 0 320 122" caption="每個 token 一欄，實心格是真的有計算的 expert，虛線格是選到「什麼都不做」的空 expert，或分數沒過門檻。逗號只用 1 個，數學符號用滿 4 個">
    {#each [["今天", 2], ["，", 1], ["求", 3], ["∫", 4], ["x²", 4], ["dx", 3], ["。", 1]] as [t, k], i}
      {#each range(4) as j}<rect x={22 + i * 41} y={74 - j * 19} width="30" height="16" rx="2" class={j < k ? "b mlp" : "b off dash"} />{/each}
      <text x={37 + i * 41} y="106" text-anchor="middle">{t}</text>
    {/each}
  </Figure>
{:else if name === "routing-free"}
  <Figure title="每個 expert 自己決定要不要啟用" viewBox="0 0 320 126" caption="沒有 router。token 送給每個 expert 的 gate，長條是各自的反應強度，超過門檻（虛線）的 expert 才啟用（橘），其他輸出 0。這個 token 剛好啟用了 2 個，別的 token 可能是 1 個或 4 個">
    {@render cell(8, 52, 40, 22, "b", "token")}
    {#each [.35, .85, .2, .7, .3] as v, e}
      <rect x={90 + e * 44} y={82 - v * 62} width="22" height={v * 62} fill={v > .5 ? "var(--mlp)" : "var(--line)"} />
      <text x={101 + e * 44} y="97" text-anchor="middle" class="m">expert {e + 1}</text><text x={101 + e * 44} y="112" text-anchor="middle" class="m">{v > .5 ? "啟用" : "0"}</text>
    {/each}
    <line x1="80" y1="82.5" x2="308" y2="82.5" class="ln" /><line x1="80" y1="51" x2="308" y2="51" stroke="var(--edge)" stroke-dasharray="4 3" /><text x="308" y="46" text-anchor="end" class="m">門檻</text>
    <path d="M 50 63 H 76" class="arr" />
  </Figure>
{:else if name === "hetero-moe"}
  <Figure title="先選多大的組，再選組裡的 expert" viewBox="0 0 320 140" caption="三組 expert 大小不同。逗號先選到小的組，再挑其中一個；困難的符號選到大的組。同一組裡大小相同，計算時可以湊成一批">
    {@render cell(8, 26, 42, 20, "b", "，")}{@render cell(8, 82, 42, 20, "b", "∫")}
    {#each [[16, 12], [54, 20], [100, 30]] as [y0, h], g}
      <rect x="112" y={y0 - 5 - g * 2} width="200" height={h + 12} rx="4" fill="none" stroke="var(--line)" />
      {#each range(4) as e}<rect x={150 + e * 40} y={y0 + 1 - g * 2} width="32" height={h} rx="2" class={"b " + ((g === 0 && e === 1) || (g === 2 && e === 2) ? "mlp" : "")} />{/each}
      <text x="131" y={y0 + h / 2 + 4 - g * 2} text-anchor="middle" class="m">{["小", "中", "大"][g]}</text>
    {/each}
    <path d="M 52 36 L 108 24" class="arr" /><path d="M 52 92 L 108 108" class="arr" />
  </Figure>
{:else if name === "global-experts"}
  <Figure title="每層都去同一個專家中心" viewBox="0 0 320 132" caption="一般的 MoE 每層各有一整組 expert。GMoE 讓所有層共用中間這一組 global expert，每層只另外留一個自己的 local expert（藍）。router 的狀態跨層傳遞，記得前面去過哪裡">
    {#each range(3) as l}
      {@render box(10, 92 - l * 40, 58, 26, "b", "第 " + (l + 1) + " 層")}{@render cell(74, 95 - l * 40, 38, 20, "b emb", "local")}
      <path d="M 114 {105 - l * 40} L 182 {[84, 64, 44][l]}" class="arr" />
      {#if l < 2}<path d="M 24 {90 - l * 40} V {80 - l * 40}" class="arr" />{/if}
    {/each}
    <rect x="186" y="18" width="124" height="92" rx="5" fill="none" stroke="var(--mlp)" /><text x="248" y="124" text-anchor="middle" class="m">所有層共用的 global expert</text>
    {#each range(8) as e}{@render cell(196 + (e % 4) * 27, 34 + (e >> 2) * 34, 23, 24, "b mlp", "E" + (e + 1))}{/each}
  </Figure>
{:else if name === "peer"}
  <Figure title="像找座位：先找排，再找號" viewBox="0 0 320 140" caption="每一格是一個只有一個神經元的 expert。query 的前半挑出最合適的 2 列，後半挑出最合適的 2 欄，交叉的 4 格就是候選。64 格只比對 16 次；一百萬格也只要約兩千次">
    {#each range(8) as r}{#each range(8) as c}<rect x={128 + c * 13} y={18 + r * 13} width="11" height="11" rx="1.5" class={"b " + ([2, 5].includes(r) && [1, 6].includes(c) ? "mlp" : [2, 5].includes(r) || [1, 6].includes(c) ? "attn" : "off")} />{/each}{/each}
    {#each [2, 5] as r}<path d="M 104 {23.5 + r * 13} H 124" class="arr" />{/each}{#each [1, 6] as c}<path d="M {133.5 + c * 13} 4 V 15" class="arr" />{/each}
    {@render cell(14, 48, 82, 20, "b attn", "query 前半：列")}{@render cell(236, 4, 78, 18, "b attn", "query 後半：欄")}
    <text x="180" y="136" text-anchor="middle" class="m">交叉的格子＝要用的 expert</text>
  </Figure>
{:else if name === "moe-attention"}
  <Figure title="attention 也分組，KV 共用一份" viewBox="0 0 320 122" caption="4 個 attention expert 各有自己的 Q 和輸出投影，router 替這個 token 選了 2 個（紫）。它們讀的是同一份 K、V，所以 KV cache 不會因為 expert 變多而變大">
    {@render cell(8, 48, 44, 22, "b", "token")}<path d="M 54 59 H 68" class="arr" />{@render cell(72, 48, 44, 22, "b norm", "router")}
    {#each range(4) as e}{@const on = e === 1 || e === 2}{#if on}<path d="M 118 59 L 144 {19 + e * 28}" class="arr" /><path d="M 226 {19 + e * 28} L 248 {50 + (e - 1) * 16}" class="arr" />{/if}{@render cell(148, 9 + e * 28, 76, 20, on ? "b attn" : "b off", "Q、O 投影 " + (e + 1))}{/each}
    {@render box(252, 38, 60, 42, "b mlp", "K、V", "共用一份")}
  </Figure>
{:else if name === "mod"}
  <Figure title="每一層只處理一部分 token" viewBox="0 0 320 128" caption="6 個 token、4 層，每層只處理分數最高的 3 個（實心），其他沿著虛線直接通過。每層的工作量固定，但重要的 token 會走過更多層">
    {#each [[0, 2, 3], [2, 3, 5], [1, 2, 3], [0, 2, 3]] as on, l}
      <text x="8" y={107 - l * 25} class="m">第 {l + 1} 層</text>
      {#each range(6) as t}{#if on.includes(t)}<rect x={56 + t * 43} y={94 - l * 25} width="32" height="17" rx="3" class="b mlp" />{:else}<line x1={72 + t * 43} y1={114 - l * 25} x2={72 + t * 43} y2={91 - l * 25} stroke="var(--edge)" stroke-dasharray="3 3" />{/if}{/each}
    {/each}
    {#each ["我", "的", "答案", "是", "，", "42"] as w, t}<text x={72 + t * 43} y="125" text-anchor="middle" class="m">{w}</text>{/each}
  </Figure>
{:else if name === "scmoe"}
  <Figure title="expert 提早出發，傳輸藏在計算後面" viewBox="0 0 320 130" caption="上面：先算完 attention，才送出 token、算 expert、收回。下面：expert 用前一層的結果先出發，傳送和計算的同時，本地的 attention 和 shared expert 也在算，總時間縮短">
    <text x="8" y="14" class="m">一般的 MoE</text>
    {#each [[10, 62, "b attn", "attention"], [74, 38, "b", "傳送"], [114, 74, "b mlp", "expert"], [190, 38, "b", "收回"], [230, 66, "b mlp", "shared"]] as [x, w, c, t]}{@render cell(x, 20, w, 18, c, t)}{/each}
    <text x="8" y="66" class="m">ScMoE</text>
    {#each [[10, 38, "b", "傳送"], [50, 74, "b mlp", "expert"], [126, 38, "b", "收回"]] as [x, w, c, t]}{@render cell(x, 72, w, 18, c, t)}{/each}
    {#each [[10, 62, "b attn", "attention"], [74, 66, "b mlp", "shared"]] as [x, w, c, t]}{@render cell(x, 93, w, 18, c, t)}{/each}
    <line x1="166" y1="68" x2="166" y2="114" stroke="var(--ok)" stroke-dasharray="3 3" /><text x="172" y="94" class="m">提早完成</text>
    <path d="M 10 123 H 306" class="arr" /><text x="306" y="118" text-anchor="end" class="m">時間</text>
  </Figure>
{:else if name === "head-parallel"}
  <Figure title="每張 GPU 固定收同一段" viewBox="0 0 320 134" caption="每個 token 切成 3 段，第 1 段一律送 GPU 1，第 2 段送 GPU 2。每張 GPU 收到的量永遠相同；要用哪幾個 expert 由該 GPU 上自己的 router 決定，不影響傳輸">
    {#each range(3) as t}<text x="8" y={35 + t * 36} class="m">token {t + 1}</text>{#each ["attn", "mlp", "emb"] as c, h}{@render cell(50 + h * 24, 22 + t * 36, 22, 20, "b " + c, h + 1)}{/each}{/each}
    {#each ["attn", "mlp", "emb"] as c, h}
      {#each range(3) as t}<line x1="122" y1={32 + t * 36} x2="194" y2={26 + h * 42} stroke={`var(--${c})`} stroke-opacity=".5" />{/each}
      <rect x="196" y={8 + h * 42} width="116" height="36" rx="4" class={"b " + c} /><text x="204" y={21 + h * 42} class="m">GPU {h + 1}：3 份第 {h + 1} 段</text>
      {#each range(6) as e}<rect x={204 + e * 17} y={27 + h * 42} width="14" height="12" rx="2" class={"b " + ([[1, 4], [0, 3], [2, 5]][h].includes(e) ? "on" : "off")} />{/each}
    {/each}
  </Figure>
{:else if name === "upcycling"}
  <Figure title="複製 FFN，再慢慢分化" viewBox="0 0 320 124" caption="左：訓練好的 dense FFN。中：複製成 4 份當 expert，一開始完全相同，router 是新的。右：繼續訓練之後，每個 expert 收到不同的 token，逐漸變成不同的專長">
    {@render box(10, 40, 54, 34, "b mlp", "FFN")}<path d="M 68 57 H 92" class="arr" /><text x="80" y="50" text-anchor="middle" class="m">複製</text>
    {#each range(4) as e}{@render cell(98, 16 + e * 24, 54, 20, "b mlp", "expert " + (e + 1))}{/each}
    <path d="M 158 57 H 200" class="arr" /><text x="179" y="50" text-anchor="middle" class="m">繼續訓練</text>
    {#each [["attn", "程式"], ["mlp", "數學"], ["emb", "中文"], ["norm", "標點"]] as [c, t], e}{@render cell(208, 16 + e * 24, 96, 20, "b " + c, "expert " + (e + 1) + "：" + t)}{/each}
  </Figure>
{:else if name === "eplb"}
  <Figure title="熱門的 expert 多放一份" viewBox="0 0 320 142" caption="方塊的高度是流量。左邊每張 GPU 固定放 2 個 expert，GPU 1 的負載是 11，大家都要等它。右邊把 expert 1 複製成 3 份分散開來，其他重新安排，最忙的 GPU 只剩 6">
    {#each [[[[0, 9], [1, 2]], [[2, 3], [3, 2]], [[4, 1], [5, 1]]], [[[0, 3], [1, 2], [4, 1]], [[0, 3], [2, 3]], [[0, 3], [3, 2], [5, 1]]]] as side, s}
      {#each side as g, i}{@const x = 16 + s * 164 + i * 46}
        {#each g as [e, h], j}{@const below = g.slice(0, j).reduce((a, q) => a + q[1], 0)}<rect {x} y={108 - (below + h) * 8} width="38" height={h * 8 - 1} rx="2" class={"b " + (e === 0 ? "mlp" : "")} /><text x={x + 19} y={108 - (below + h / 2) * 8 + 3} text-anchor="middle" class="m">{h > 1 ? "E" + (e + 1) : ""}</text>{/each}
        <text x={x + 19} y="121" text-anchor="middle" class="m">GPU {i + 1}</text>
      {/each}
      <text x={81 + s * 164} y="136" text-anchor="middle" class="m">{s ? "複製並重排：最忙 6" : "原本：最忙 11"}</text>
    {/each}
    <line x1="160" y1="16" x2="160" y2="126" stroke="var(--line)" />
  </Figure>
{:else if name === "expert-offload"}
  <Figure title="搬權重過來，或把 token 送過去" viewBox="0 0 320 128" caption="GPU 只放得下 3 個 expert（橘）。用到 expert 7 時有兩個選擇：把整個 expert 的權重搬到 GPU（粗箭頭，資料量大），或把很小的 token 向量送去 CPU，在那裡算完再送回（細箭頭）">
    <rect x="6" y="8" width="128" height="112" rx="5" fill="none" stroke="var(--line)" /><text x="70" y="22" text-anchor="middle" class="m">GPU</text>
    <rect x="206" y="8" width="108" height="112" rx="5" fill="none" stroke="var(--line)" /><text x="260" y="22" text-anchor="middle" class="m">CPU 記憶體</text>
    {@render cell(16, 32, 108, 20, "b attn", "attention、router")}{#each [1, 4, 5] as e, i}{@render cell(16 + i * 37, 60, 33, 20, "b mlp", "E" + e)}{/each}{@render cell(16, 90, 40, 18, "b", "token")}
    {#each [2, 3, 6, 7, 8, 9] as e, i}{@render cell(216 + (i % 3) * 31, 42 + (i / 3 | 0) * 34, 27, 26, e === 7 ? "b mlp" : "b", "E" + e)}{/each}
    <line x1="202" y1="66" x2="142" y2="66" stroke="var(--mlp)" stroke-width="5" /><path d="M 146 58 L 136 66 L 146 74 Z" fill="var(--mlp)" /><text x="171" y="54" text-anchor="middle" class="m">搬權重</text>
    <path d="M 138 96 H 202" class="arr" /><path d="M 202 103 H 138" class="arr" /><text x="171" y="116" text-anchor="middle" class="m">送 token</text>
  </Figure>
{:else if name === "expert-pruning"}
  <Figure title="貢獻小的整個刪掉" viewBox="0 0 320 118" caption="長條是每個 expert 的貢獻：被選中時的權重 × 輸出的大小，在校正資料上平均。最低的 3 個（灰）整個移除，剩下 5 個仍是一般的 MoE，推論引擎不用改">
    {#each sal as v, e}<rect x={24 + e * 36} y={84 - v * 70} width="26" height={v * 70} rx="1.5" fill={v > .3 ? "var(--mlp)" : "var(--line)"} /><text x={37 + e * 36} y="98" text-anchor="middle" class="m">E{e + 1}</text><text x={37 + e * 36} y="112" text-anchor="middle" class="m">{v > .3 ? "留" : "刪"}</text>{/each}
    <line x1="16" y1="84.5" x2="310" y2="84.5" class="ln" />
  </Figure>
{:else if name === "moe-quant"}
  <Figure title="怕量化的 expert 給比較多 bit" viewBox="0 0 320 118" caption="router 和 attention 很小，保持高精度。8 個 expert 依量化後的影響分到 2–8 bit，平均 4.5 bit，和全部用同樣的 bit 相比，總大小相近但品質更好">
    {@render cell(10, 14, 58, 28, "b norm", "router 16")}{@render cell(10, 50, 58, 28, "b attn", "attn 8")}
    {#each eBits as b, e}<rect x={88 + e * 28} y={84 - b * 8.5} width="21" height={b * 8.5} rx="1.5" fill="var(--mlp)" fill-opacity={.25 + b * .09} /><text x={98.5 + e * 28} y="97" text-anchor="middle" class="m">{b}</text><text x={98.5 + e * 28} y="111" text-anchor="middle" class="m">E{e + 1}</text>{/each}
    <line x1="82" y1="84.5" x2="312" y2="84.5" class="ln" /><text x="39" y="97" text-anchor="middle" class="m">bit 數</text>
  </Figure>
{:else if name === "routing-replay"}
  <Figure title="檢討時走和當時一樣的路" viewBox="0 0 320 134" caption="生成時這個 token 走了 expert 2、5。訓練時因為微小的數值誤差，重新選擇可能變成 2、4，算出的機率就對不上（中間）。Routing replay 直接套用記錄下來的 2、5（下面）">
    {#each [["生成（推論引擎）", [1, 4], 0], ["訓練：重新選", [1, 3], 1], ["訓練：重播", [1, 4], 2]] as [lab, on, r]}
      <text x="8" y={26 + r * 42} class="m">{lab}</text>
      {#each range(6) as e}{@render cell(104 + e * 29, 12 + r * 42, 25, 20, on.includes(e) ? (r === 1 && e === 3 ? "b emb" : "b mlp") : "b off", e + 1)}{/each}
      <text x="284" y={26 + r * 42} class="m">{["記錄", "不同", "一致"][r]}</text>
    {/each}
    <path d="M 312 26 C 324 50 324 90 308 104" class="arr" />
  </Figure>
{:else if name === "modular-moe"}
  <Figure title="只交出 expert，資料留在原地" viewBox="0 0 320 130" caption="每個單位用自己的資料訓練一個 expert，只送出權重。組合時和公開的 expert 並排，router 也只是多一列。單位 B 想退出時，把它的 expert 拿掉就好（虛線）">
    {#each [["單位 A", "mlp"], ["單位 B", "emb"], ["單位 C", "norm"]] as [t, c], i}
      <rect x="8" y={8 + i * 40} width="122" height="34" rx="4" fill="none" stroke="var(--line)" /><text x="16" y={29 + i * 40} class="m">{t}</text>{@render cell(48, 16 + i * 40, 32, 18, "b", "資料")}{@render cell(90, 16 + i * 40, 34, 18, "b " + c, "expert")}
      <path d="M 132 {25 + i * 40} L 193 {54 + i * 24}" class="arr" />
    {/each}
    <rect x="196" y="6" width="116" height="116" rx="5" class="b" /><text x="254" y="20" text-anchor="middle" class="m">組合後的 MoE</text>
    {@render cell(208, 27, 92, 17, "b attn", "公開 expert")}{#each [["A", "mlp"], ["B", "off dash"], ["C", "norm"]] as [t, c], i}{@render cell(208, 47 + i * 24, 92, 17, "b " + c, "expert " + t)}{/each}
  </Figure>
{:else if name === "lora-moe"}
  <Figure title="凍結的模型，加上幾個 LoRA 混合" viewBox="0 0 320 128" caption="輸入同時走原本的權重（凍結）和 3 個小小的 LoRA。router 看輸入決定比例，這裡是程式 0.7、翻譯 0.3、客服 0，加權之後加到原本的輸出上">
    {@render cell(8, 52, 38, 22, "b", "x")}<path d="M 48 60 L 98 22" class="arr" /><path d="M 48 66 L 98 84" class="arr" />
    {@render cell(102, 8, 140, 24, "b off", "原權重（凍結）")}
    {#each [["程式", .7], ["翻譯", .3], ["客服", 0]] as [t, w], i}{@render cell(102, 48 + i * 26, 84, 20, w ? "b mlp" : "b off", "LoRA：" + t)}<text x="196" y={62 + i * 26} class="m">× {w}</text><rect x="222" y={54 + i * 26} width={w * 28 + 1} height="8" fill="var(--mlp)" />{/each}
    <circle cx="284" cy="62" r="10" class="b" /><text x="284" y="66" text-anchor="middle">+</text><path d="M 244 20 L 278 52" class="arr" /><path d="M 254 74 L 272 67" class="arr" />
  </Figure>
{:else if name === "cmp-moe-serving"}
  <Figure title="問題不同，用的方法也不同" viewBox="0 0 320 138" tall caption="部署 MoE 時常見的四種瓶頸，和各自對應的技術。它們處理的是不同的問題，可以一起使用">
    {#each [["記憶體放不下", "刪減、量化、offload", "mlp"], ["GPU 忙閒不均", "EPLB：複製熱門 expert", "attn"], ["等待傳輸", "ScMoE、Head Parallel", "emb"], ["每個 token 都算太多", "動態 k、跳過 expert", "norm"]] as [p, s, c], i}
      {@render cell(8, 8 + i * 32, 118, 24, "b", p)}<path d="M 128 {20 + i * 32} H 154" class="arr" />{@render cell(158, 8 + i * 32, 154, 24, "b " + c, s)}
    {/each}
  </Figure>
{/if}
