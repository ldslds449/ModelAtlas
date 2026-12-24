<!-- KV cache 新技術：合併、跨層壓縮、量化、低秩、預測未來的淘汰、檢索、非前綴重用、傳輸壓縮、KV 池、逐層載入、還原、保留時間、隔離、跨模型傳遞 -->
<script>
  import Figure from "./Figure.svelte";
  let { name } = $props();
  const range = n => Array.from({ length: n }, (_, i) => i);
  // KIVI：3 個 token × 6 個通道，第 3 個通道總是特別大
  const kv = [[1, 2, 9, 1, 2, 1], [2, 1, 8, 1, 1, 2], [1, 1, 9, 2, 1, 1]];
  // TurboQuant：旋轉前後每一維的大小
  const before = [4, 6, 44, 5, 3, 7, 30, 4], after = [20, 15, 22, 18, 24, 16, 19, 21];
  // 混合精度：每個 token 分到的 bit
  const bits = [16, 2, 0, 8, 2, 0, 4, 16, 0, 2, 4, 8];
  // R-KV：重要性、重複程度
  const rk = [["設 x=3", .9, .1], ["再檢查", .8, .9], ["再檢查", .8, .9], ["得 y=7", .8, .1], ["再檢查", .85, .2]];
  const rkKeep = new Set([0, 3, 4]);
  // 預測未來：過去和未來的 attention
  const past = [.9, .2, .1, .7, .15, .1, .2, .1], fut = [.3, .1, .8, .6, .1, .7, .1, .2];
  const top = (a, k) => new Set(a.map((v, i) => [v, i]).sort((x, y) => y[0] - x[0]).slice(0, k).map(x => x[1]));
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

{#if name === "kv-merging"}
  <Figure title="相近的 token 合成一格，其他照舊" viewBox="0 0 320 112" caption="上排是原本的 8 個 token。第 2–4 個的 key 很像，合成一格；第 6、7 個也是。cache 從 8 格變成 5 格，被合併的內容留下加權平均後的大意">
    <text x="8" y="28" class="m">之前</text><text x="8" y="92" class="m">之後</text>
    {#each range(8) as i}{@render cell(40 + i * 33, 14, 29, 20, [1, 2, 3].includes(i) ? "b attn" : [5, 6].includes(i) ? "b mlp" : "b", i + 1)}{/each}
    {#each [[0, [0]], [1, [1, 2, 3]], [2, [4]], [3, [5, 6]], [4, [7]]] as [j, src]}
      {#each src as i}<line x1={54 + i * 33} y1="34" x2={80 + j * 45} y2="78" class="ln" stroke-opacity=".6" />{/each}
      {@render cell(60 + j * 45, 78, 40, 20, j === 1 ? "b attn" : j === 3 ? "b mlp" : "b", src.map(i => i + 1).join("+"))}
    {/each}
  </Figure>
{:else if name === "kv-layer-merge"}
  <Figure title="兩層的方向幾乎相同，只存一份" viewBox="0 0 320 112" caption="同一個 token 在相鄰兩層的 key 方向很接近、長度不同。方向（紫）只存一份給兩層共用，長度（橘框的數字）各存一個，需要時相乘還原">
    <text x="8" y="26" class="m">第 20 層</text><text x="8" y="66" class="m">第 21 層</text>
    <path d="M 52 40 L 118 14" class="arr" /><path d="M 52 80 L 100 59" class="arr" />
    <text x="122" y="16" class="m">長度 7.1</text><text x="104" y="58" class="m">長度 5.2</text>
    <path d="M 164 48 H 192" class="arr" />
    {@render box(200, 12, 108, 30, "b attn", "共用的方向")}
    {@render cell(200, 52, 50, 22, "b mlp", "7.1")}{@render cell(258, 52, 50, 22, "b mlp", "5.2")}
    <text x="225" y="88" text-anchor="middle" class="m">第 20 層</text><text x="283" y="88" text-anchor="middle" class="m">第 21 層</text>
    <text x="254" y="106" text-anchor="middle" class="m">兩份 KV → 一份多一點</text>
  </Figure>
{:else if name === "kivi"}
  <Figure title="K 直著分組，V 橫著分組" viewBox="0 0 320 122" caption="格子裡是數值的大小。K 的第 3 個通道每個 token 都特別大，直著分組（一欄一把尺）時，大數字只影響那一欄。V 沒有固定的大通道，所以橫著分組（一個 token 一把尺），新 token 來了直接量化">
    <text x="78" y="12" text-anchor="middle">K：每個通道一組 scale</text><text x="242" y="12" text-anchor="middle">V：每個 token 一組 scale</text>
    {#each kv as row, r}{#each row as v, c}{@render cell(18 + c * 20, 24 + r * 22, 18, 18, v > 5 ? "b mlp" : "b", v)}{@render cell(184 + c * 20, 24 + r * 22, 18, 18, "b", 1 + (r * 2 + c * 3) % 3)}{/each}{/each}
    {#each range(6) as c}<rect x={16.5 + c * 20} y="21" width="21" height="68" rx="3" fill="none" stroke="var(--attn)" stroke-width="1.3" />{/each}
    {#each range(3) as r}<rect x="181" y={21.5 + r * 22} width="124" height="22" rx="3" fill="none" stroke="var(--attn)" stroke-width="1.3" />{/each}
    <text x="78" y="106" text-anchor="middle" class="m">橫向是通道、直向是 token</text><text x="242" y="106" text-anchor="middle" class="m">紫框＝共用一把尺</text>
  </Figure>
{:else if name === "turboquant"}
  <Figure title="旋轉之後，每一維都差不多大" viewBox="0 0 320 118" caption="左邊是原本的向量，少數幾維特別大，刻度很難設。乘上隨機旋轉矩陣之後（右邊），大小平均分散到每一維，分布事先就知道，可以直接用同一組算好的刻度（虛線）">
    {#each before as v, i}<rect x={14 + i * 14} y={84 - v * 1.4} width="10" height={v * 1.4} fill="var(--mlp)" />{/each}
    {#each after as v, i}<rect x={196 + i * 14} y={84 - v * 1.4} width="10" height={v * 1.4} fill="var(--attn)" />{/each}
    <line x1="10" y1="84.5" x2="126" y2="84.5" class="ln" /><line x1="192" y1="84.5" x2="308" y2="84.5" class="ln" />
    {#each [10, 20, 30] as s}<line x1="192" y1={84 - s * 1.4} x2="308" y2={84 - s * 1.4} stroke="var(--edge)" stroke-dasharray="3 3" stroke-width=".8" />{/each}
    <path d="M 134 54 H 184" class="arr" /><text x="158" y="46" text-anchor="middle" class="m">隨機旋轉</text>
    <text x="68" y="102" text-anchor="middle" class="m">少數維度特別大</text><text x="250" y="102" text-anchor="middle" class="m">共用同一組刻度</text>
  </Figure>
{:else if name === "kv-mixed-quant"}
  <Figure title="總位元固定，重要的 token 分到比較多" viewBox="0 0 320 112" caption="12 個 token 的長條高度是分到的 bit 數。重要的保留 16 bit，次要的 2–8 bit，0 bit 就是刪掉。這個例子平均約 5 bit，但關鍵的 token 完全沒有損失">
    {#each bits as b, i}
      <rect x={16 + i * 24.5} y={82 - Math.max(b, .6) * 4.2} width="18" height={Math.max(b, .6) * 4.2} rx="1.5" fill={b === 16 ? "var(--attn)" : b ? "var(--mlp)" : "var(--line)"} fill-opacity={b === 16 || !b ? 1 : .35 + b * .07} />
      <text x={25 + i * 24.5} y="96" text-anchor="middle" class="m">{b || "刪"}</text>
    {/each}
    <line x1="12" y1="82.5" x2="308" y2="82.5" class="ln" />
  </Figure>
{:else if name === "fp4-kv"}
  <Figure title="GPU 直接認得的 4-bit 格式" viewBox="0 0 320 116" caption="每 16 個數字各用 4 bit，共用一個 8-bit 的 scale，合計 72 bit，平均 4.5 bit。Blackwell 可以直接拿來做矩陣乘法；沒有 FP4 運算的 Hopper 先在暫存器裡轉成 FP8">
    {#each range(16) as i}{@render cell(14 + i * 14.5, 14, 13, 18, "b attn", 4)}{/each}
    {@render cell(252, 14, 54, 18, "b mlp", "scale 8")}
    <path d="M 100 36 V 56" class="arr" /><path d="M 220 36 V 56" class="arr" />
    {@render box(30, 60, 130, 32, "b", "Blackwell", "直接做 FP4 矩陣乘法")}{@render box(170, 60, 130, 32, "b", "Hopper", "先轉成 FP8 再算")}
    <text x="160" y="110" text-anchor="middle" class="m">16 × 4 + 8 = 72 bit（BF16 要 256 bit）</text>
  </Figure>
{:else if name === "kv-lowrank"}
  <Figure title="只存投影後的短向量，用時再還原" viewBox="0 0 320 112" caption="原本每個 token 的 key 有 8 格（實際上千維）。把 $W_K$ 拆成 $A$、$B$ 兩個小矩陣，cache 只存 3 格的中間結果，算 attention 之前再乘 $B$ 變回 8 格">
    {#each range(8) as i}{@render cell(12, 10 + i * 11, 16, 10, "b")}{/each}<text x="20" y="108" text-anchor="middle" class="m">x</text>
    <path d="M 34 54 H 84" class="arr" /><text x="58" y="47" text-anchor="middle" class="m">乘 A</text>
    <rect x="92" y="24" width="86" height="58" rx="5" class="b attn" /><text x="135" y="18" text-anchor="middle" class="m">存進 KV cache</text>
    {#each range(3) as i}{@render cell(127, 36 + i * 12, 16, 11, "b on")}{/each}
    <path d="M 186 54 H 246" class="arr" /><text x="215" y="47" text-anchor="middle" class="m">乘 B</text>
    {#each range(8) as i}{@render cell(254, 10 + i * 11, 16, 10, "b mlp")}{/each}<text x="262" y="108" text-anchor="middle" class="m">k（還原）</text>
  </Figure>
{:else if name === "future-kv"}
  <Figure title="過去重要的，不一定是之後要用的" viewBox="0 0 320 128" caption="8 個 token 只能留 3 個（有顏色）。上排依照讀 prompt 時的 attention 挑，下排依照估計的未來 query 挑。真正回答時會用到第 3、6 個，只看過去就會把它們丟掉">
    {#each [[past, 50, "看過去"], [fut, 110, "估計未來"]] as [arr, y0, lab]}
      <text x="8" y={y0 - 14} class="m">{lab}</text>
      {#each arr as v, i}<rect x={66 + i * 30} y={y0 - v * 40} width="20" height={v * 40} rx="1.5" fill={top(arr, 3).has(i) ? "var(--attn)" : "var(--line)"} /><text x={76 + i * 30} y={y0 + 11} text-anchor="middle" class="m">{i + 1}</text>{/each}
      <line x1="60" y1={y0 + .5} x2="306" y2={y0 + .5} class="ln" />
    {/each}
  </Figure>
{:else if name === "rkv"}
  <Figure title="重要，而且沒有重複，才留下" viewBox="0 0 320 124" caption="思考過程裡三次「再檢查」都很重要，但內容幾乎一樣。每段的分數是重要性減去和別人重複的程度，前兩次重複所以刪掉（灰），只留一次，空間留給不同的線索">
    {#each rk as [t, imp, red], i}
      {@render cell(44 + i * 54, 8, 48, 20, rkKeep.has(i) ? "b attn" : "b off", t)}
      <rect x={52 + i * 54} y={82 - imp * 42} width="13" height={imp * 42} fill="var(--attn)" /><rect x={70 + i * 54} y={82 - red * 42} width="13" height={red * 42} fill="var(--mlp)" />
      <text x={68 + i * 54} y="98" text-anchor="middle" class="m">{rkKeep.has(i) ? "留" : "刪"}</text>
    {/each}
    <line x1="42" y1="82.5" x2="312" y2="82.5" class="ln" />
    <rect x="70" y="109" width="9" height="9" fill="var(--attn)" /><text x="83" y="117" class="m">重要性</text><rect x="170" y="109" width="9" height="9" fill="var(--mlp)" /><text x="183" y="117" class="m">和別人重複的程度</text>
  </Figure>
{:else if name === "dms"}
  <Figure title="標記之後，過一會兒才真的刪" viewBox="0 0 320 118" caption="模型在讀到 token 3 時就判斷它不用長期保留（橘），但先留著，讓後面幾個 token 還能讀到它，把重點吸收進自己的表示。過了 $w$ 步之後才從 cache 刪除">
    {#each [["第 3 步：標記", 3, 0], ["第 5 步：還在", 5, 1], ["第 7 步：刪除", 7, 2]] as [lab, n, r]}
      <text x="8" y={25 + r * 34} class="m">{lab}</text>
      {#each range(n) as i}{@render cell(88 + i * 32, 12 + r * 34, 28, 20, i === 2 ? (r === 2 ? "b off dash" : "b mlp") : "b attn", i === 2 && r === 2 ? "" : i + 1)}{/each}
    {/each}
    <path d="M 230 32 C 214 40 180 42 166 33" class="arr" transform="translate(0 34)" /><text x="250" y="76" class="m">仍可讀取</text>
  </Figure>
{:else if name === "kv-retrieval"}
  <Figure title="GPU 只留索引，用到才去 CPU 拿" viewBox="0 0 320 126" caption="完整的 KV 放在 CPU。GPU 上只有每段的代表（索引）和最近的視窗。目前的 query 先查索引，發現第 2、5 段最相關，只把這兩段搬回 GPU">
    <rect x="6" y="6" width="308" height="50" rx="5" fill="none" stroke="var(--line)" /><text x="12" y="19" class="m">GPU</text>
    <rect x="6" y="76" width="308" height="44" rx="5" fill="none" stroke="var(--line)" /><text x="12" y="89" class="m">CPU</text>
    {#each range(6) as i}
      <circle cx={62 + i * 32} cy="36" r="6" class={"b " + ([1, 4].includes(i) ? "attn" : "")} />
      {@render cell(48 + i * 32, 92, 28, 20, [1, 4].includes(i) ? "b attn" : "b", i + 1)}
      {#if [1, 4].includes(i)}<path d="M {62 + i * 32} 90 V 46" class="arr" />{/if}
    {/each}
    <text x="142" y="22" text-anchor="middle" class="m">索引</text>{@render cell(250, 26, 56, 20, "b mlp", "最近的")}
    <text x="278" y="106" text-anchor="middle" class="m">完整 KV</text>
  </Figure>
{:else if name === "pic-cache"}
  <Figure title="文件換了順序，KV 還是能用" viewBox="0 0 320 128" caption="三份文件的 KV 事先各自算好。這次的 prompt 順序是 C、A，prefix caching 完全命中不了；非前綴重用直接拼起來，只重算少數受前文影響的 token（橘）">
    <text x="8" y="22" class="m">存好的</text>
    {#each ["文件 A", "文件 B", "文件 C"] as d, i}{@render cell(56 + i * 88, 8, 80, 20, "b attn", d)}{/each}
    <path d="M 96 30 C 96 48 232 44 234 62" class="arr" /><path d="M 272 30 C 272 48 122 44 118 62" class="arr" />
    <text x="8" y="80" class="m">這次</text>
    {#each [[72, "文件 C"], [188, "文件 A"]] as [x, d]}
      {@render cell(x, 66, 96, 22, "b attn", d)}{#each [0, 1, 5] as k}<rect x={x + 3 + k * 15} y="68" width="9" height="18" rx="1.5" fill="var(--mlp)" fill-opacity=".75" />{/each}
    {/each}
    {@render cell(288, 66, 26, 22, "b", "問題")}
    <rect x="80" y="106" width="9" height="9" fill="var(--mlp)" /><text x="93" y="114" class="m">重算</text><rect x="150" y="106" width="9" height="9" class="b attn" /><text x="163" y="114" class="m">直接重用</text>
  </Figure>
{:else if name === "cachegen"}
  <Figure title="像線上影片一樣，網路慢就降低品質" viewBox="0 0 320 126" caption="KV 切成 5 段依序傳送，每段都準備了幾種壓縮程度。橘線是當下的頻寬：頻寬高時傳清楚的版本（高的長條），中間塞車就換成壓得更小的版本，甚至只傳文字重算">
    <path d="M 40 26 L 100 24 L 128 66 L 208 70 L 236 34 L 306 30" fill="none" stroke="var(--mlp)" stroke-width="1.6" /><text x="44" y="17" class="m">頻寬</text>
    {#each [[48, "高"], [44, "高"], [18, "低"], [8, "文字"], [38, "中"]] as [h, q], i}
      <rect x={46 + i * 53} y={98 - h} width="40" height={h} rx="2" class={"b " + (q === "文字" ? "" : "attn")} /><text x={66 + i * 53} y="112" text-anchor="middle" class="m">{q}</text>
    {/each}
    <line x1="38" y1="98.5" x2="310" y2="98.5" class="ln" /><text x="8" y="112" class="m">品質</text>
  </Figure>
{:else if name === "lossless-kv"}
  <Figure title="能壓縮的是前半段，尾數壓不動" viewBox="0 0 320 112" caption="BF16 的 16 個 bit。sign 和 exponent（紫）只出現少數幾種組合，可以換成很短的代碼；尾數（白）接近隨機，只能照存。整體大約剩下 7 成，解開後和原本逐 bit 相同">
    {#each range(16) as i}{@render cell(40 + i * 15, 12, 13.5, 20, i < 9 ? "b attn" : "b", "")}{/each}
    <text x="107" y="44" text-anchor="middle" class="m">sign ＋ exponent（9 bit）</text><text x="227" y="44" text-anchor="middle" class="m">尾數（7 bit）</text>
    <path d="M 107 50 V 64" class="arr" /><path d="M 227 50 V 64" class="arr" />
    {#each range(4) as i}{@render cell(78 + i * 15, 68, 13.5, 20, "b attn", "")}{/each}{#each range(7) as i}{@render cell(175 + i * 15, 68, 13.5, 20, "b", "")}{/each}
    <text x="107" y="102" text-anchor="middle" class="m">短代碼</text><text x="227" y="102" text-anchor="middle" class="m">原樣保存</text>
  </Figure>
{:else if name === "kv-pool"}
  <Figure title="所有機器共用一個 KV 倉庫" viewBox="0 0 320 126" caption="GPU 1 算過的 system prompt 放進共用的池子，GPU 2 和 GPU 3 遇到相同開頭時直接拿，不必各自重算。池子由各台機器的 CPU 記憶體和 SSD 合成，透過 RDMA 或 CXL 存取">
    {#each range(3) as i}{@render box(20 + i * 100, 8, 80, 28, "b", "GPU " + (i + 1), "")}{/each}
    <path d="M 60 38 V 68" class="arr" /><path d="M 160 68 V 40" class="arr" /><path d="M 260 68 V 40" class="arr" />
    <text x="66" y="57" class="m">寫入</text><text x="166" y="57" class="m">讀取</text><text x="266" y="57" class="m">讀取</text>
    <rect x="14" y="72" width="292" height="46" rx="6" class="b emb" /><text x="24" y="86" class="m">KV 池（DRAM ＋ SSD）</text>
    {#each ["system prompt", "文件 A", "對話 17", "…"] as t, i}{@render cell(i ? 38 + i * 66 : 22, 92, i ? 60 : 76, 20, i ? "b" : "b attn", t)}{/each}
  </Figure>
{:else if name === "layerwise-kv"}
  <Figure title="載入和計算同時進行" viewBox="0 0 320 128" caption="4 層的 KV 要載入（灰）再計算（紫）。上面等全部載完才開始算；下面第 1 層一到就先算，同時載入第 2 層，載入時間幾乎都被計算蓋住">
    <text x="8" y="14" class="m">全部載完才算</text>
    {#each range(4) as i}{@render cell(14 + i * 34, 20, 32, 14, "b", "載 " + (i + 1))}{@render cell(150 + i * 38, 36, 36, 14, "b attn", "算 " + (i + 1))}{/each}
    <text x="8" y="72" class="m">逐層</text>
    {#each range(4) as i}{@render cell(14 + i * 38, 78, 32, 14, "b", "載 " + (i + 1))}{@render cell(48 + i * 38, 94, 36, 14, "b attn", "算 " + (i + 1))}{/each}
    <line x1="200" y1="76" x2="200" y2="112" stroke="var(--ok)" stroke-dasharray="3 3" /><text x="206" y="105" class="m">提早完成</text>
    <path d="M 14 120 H 306" class="arr" /><text x="298" y="116" text-anchor="end" class="m">時間</text>
  </Figure>
{:else if name === "kv-restore"}
  <Figure title="兩端同時進行，在中間會合" viewBox="0 0 320 112" caption="10 段被淘汰的 KV。GPU 從開頭往後重算（紫），儲存從尾端往前讀回（藍），哪邊快就多做幾段，直到會合。重算只能從前面開始，因為後面的 token 要看到前面">
    {#each range(10) as i}{@render cell(20 + i * 28.5, 40, 25, 24, i < 4 ? "b attn" : "b emb", i + 1)}{/each}
    <path d="M 22 28 H 128" class="arr" /><path d="M 302 28 H 140" class="arr" />
    <text x="70" y="20" text-anchor="middle" class="m">GPU 重算</text><text x="226" y="20" text-anchor="middle" class="m">從 SSD 讀回</text>
    <line x1="132.5" y1="34" x2="132.5" y2="76" stroke="var(--edge)" stroke-dasharray="3 3" /><text x="132" y="90" text-anchor="middle" class="m">會合點依兩邊的速度自動決定</text>
  </Figure>
{:else if name === "kv-ttl"}
  <Figure title="工具執行時，先把 KV 留著" viewBox="0 0 320 128" caption="agent 輸出工具呼叫後暫停。上面：KV 立刻被淘汰，回來時要重新 prefill。下面：預計工具很快完成，KV 在期限（TTL）內釘在 GPU，回來直接接著生成">
    {#each [["請求結束就淘汰", 22, false], ["設定保留時間", 78, true]] as [lab, y, keep]}
      <text x="8" y={y - 8} class="m">{lab}</text>
      {@render cell(10, y, 62, 18, "b attn", "生成")}{@render cell(76, y, 78, 18, "b dash", "工具執行")}
      {#if keep}{@render cell(158, y, 80, 18, "b attn", "接著生成")}<rect x="76" y={y + 22} width="104" height="7" rx="2" fill="var(--emb)" fill-opacity=".7" /><text x="186" y={y + 29} class="m">KV 保留到 TTL</text>
      {:else}{@render cell(158, y, 78, 18, "b mlp", "重新 prefill")}{@render cell(240, y, 70, 18, "b attn", "接著生成")}{/if}
    {/each}
    <path d="M 10 120 H 310" class="arr" />
  </Figure>
{:else if name === "cartridge"}
  <Figure title="把整份文件練成一張小抄" viewBox="0 0 320 124" caption="上面：每次提問都要載入整份文件的 KV。下面：事先讓模型針對文件自問自答，訓練出很短的一段 KV，之後每次提問只載入這一小段">
    <text x="8" y="14" class="m">一般做法</text>
    {#each range(24) as i}{@render cell(10 + i * 10, 20, 8.5, 18, "b attn")}{/each}{@render cell(256, 20, 40, 18, "b", "問題")}
    <path d="M 100 42 V 74" class="arr" /><text x="108" y="61" class="m">離線訓練（自問自答），模型權重不動</text>
    <text x="8" y="92" class="m">小抄</text>{#each range(4) as i}{@render cell(82 + i * 10, 80, 8.5, 18, "b mlp")}{/each}{@render cell(126, 80, 40, 18, "b", "問題")}
    <text x="176" y="92" class="m">KV 小很多，可以重複使用</text>
  </Figure>
{:else if name === "vattention"}
  <Figure title="位址看起來連續，實體記憶體到處放" viewBox="0 0 320 122" caption="attention kernel 看到的是一段連續的 KV（上排），中間的對照由 GPU 的硬體完成，實體記憶體（下排）可以零散，也不必事先配置還沒用到的部分（虛線）">
    <text x="8" y="14" class="m">虛擬位址（程式看到的）</text>
    {#each range(6) as i}{@render cell(20 + i * 47, 20, 45, 20, i < 4 ? "b attn" : "b off dash", i < 4 ? "頁 " + (i + 1) : "未配置")}{/each}
    {#each [2, 0, 5, 3] as p, i}<path d="M {42 + i * 47} 42 L {42 + p * 47} 78" class="arr" stroke-opacity=".7" />{/each}
    {#each range(6) as i}{@const o = [2, 0, 5, 3].indexOf(i)}{@render cell(20 + i * 47, 82, 45, 20, o >= 0 ? "b attn" : "b mlp", o >= 0 ? "頁 " + (o + 1) : "別的請求")}{/each}
    <text x="8" y="116" class="m">實體 GPU 記憶體</text>
  </Figure>
{:else if name === "kv-isolation"}
  <Figure title="加上 salt，別人就命中不了" viewBox="0 0 320 128" caption="上面：共用快取時，攻擊者送出猜測的 prompt，回得特別快就表示有人送過。下面：每個租戶的雜湊加上自己的 salt，同樣的內容也不會命中，時間看不出差別">
    <text x="8" y="16" class="m">共用快取</text><text x="8" y="80" class="m">隔離後</text>
    {#each [[24, "命中", 40, "回得很快 → 猜中了"], [88, "沒命中", 130, "和其他猜測一樣慢"]] as [y, r, w, t], i}
      {@render cell(10, y, 84, 20, "b", "攻擊者的猜測")}<path d="M 96 {y + 10} H 116" class="arr" />{@render cell(120, y, 50, 20, i ? "b off" : "b attn", r)}
      <rect x="180" y={y + 5} width={w} height="10" rx="2" fill={i ? "var(--line)" : "var(--mlp)"} /><text x="180" y={y + 28} class="m">{t}</text>
    {/each}
  </Figure>
{:else if name === "kv-comm"}
  <Figure title="不寫成文字，直接交接 KV" viewBox="0 0 320 126" caption="上面：模型 A 把讀到的內容寫成摘要，模型 B 再重讀一遍。下面：把 A 的 KV cache 經過一個小的轉換網路，變成 B 能用的格式，B 直接開始回答">
    {@render box(10, 10, 62, 28, "b attn", "模型 A")}<path d="M 74 24 H 92" class="arr" />{@render cell(96, 14, 128, 20, "b", "逐字寫摘要 → 重新讀")}<path d="M 226 24 H 244" class="arr" />{@render box(248, 10, 62, 28, "b mlp", "模型 B")}
    <text x="160" y="50" text-anchor="middle" class="m">慢，沒寫出來的會漏掉</text>
    {@render box(10, 72, 62, 28, "b attn", "模型 A")}<path d="M 74 86 H 92" class="arr" />{@render cell(96, 76, 40, 20, "b attn", "KV")}<path d="M 138 86 H 146" class="arr" />{@render cell(150, 76, 34, 20, "b emb", "轉換")}<path d="M 186 86 H 194" class="arr" />{@render cell(198, 76, 40, 20, "b mlp", "KV")}<path d="M 240 86 H 246" class="arr" />{@render box(248, 72, 62, 28, "b mlp", "模型 B")}
    <text x="160" y="116" text-anchor="middle" class="m">省掉生成和重讀</text>
  </Figure>
{:else if name === "cmp-kv-compress"}
  <Figure title="KV cache 有四個方向可以縮小" viewBox="0 0 320 150" tall caption="KV cache 的大小＝token 數 × 層數 × 向量維度 × 每個數字的 bit。每一類方法各縮短一個方向，所以可以疊加使用">
    <path d="M 60 40 L 90 18 H 210 L 180 40 Z" class="b attn" /><rect x="60" y="40" width="120" height="70" class="b attn" /><path d="M 180 40 L 210 18 V 88 L 180 110 Z" class="b attn" />
    {#each range(5) as i}<line x1={80 + i * 20} y1="40" x2={80 + i * 20} y2="110" stroke="var(--attn)" stroke-opacity=".4" />{/each}{#each range(3) as i}<line x1="60" y1={57 + i * 17} x2="180" y2={57 + i * 17} stroke="var(--attn)" stroke-opacity=".4" />{/each}
    <text x="120" y="125" text-anchor="middle">token 數</text><text x="120" y="138" text-anchor="middle" class="m">淘汰、合併</text>
    <text x="30" y="72" text-anchor="middle">維度</text><text x="30" y="85" text-anchor="middle" class="m">低秩</text>
    <text x="214" y="112">層數</text><text x="214" y="125" class="m">跨層壓縮</text>
    {@render cell(236, 40, 70, 24, "b mlp", "每格 16 → 4 bit")}<text x="271" y="32" text-anchor="middle">bit 數</text><text x="271" y="78" text-anchor="middle" class="m">量化、無損壓縮</text>
  </Figure>
{/if}
