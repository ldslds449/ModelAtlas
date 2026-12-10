<!-- KV cache 的淘汰與儲存策略：eviction（StreamingLLM、H2O、SnapKV、PyramidKV、Quest）、prefix 快取淘汰、preemption、階層式快取的寫入策略、cache-aware routing，以及兩張比較總覽 -->
<script>
  import Figure from "./Figure.svelte";
  let { name } = $props();
  const N = 16;
  // 每個 token 的示意分數（kv-evict、h2o 用）
  const sc = [.9, .2, .1, .55, .15, .7, .1, .25, .6, .1, .3, .2, .4, .35, .5, .45];
  const topIdx = (arr, k, allow = () => true) => new Set(arr.map((v, i) => [v, i]).filter(([, i]) => allow(i)).sort((a, b) => b[0] - a[0]).slice(0, k).map(([, i]) => i));
  const keepTop = topIdx(sc, 6);
  const heavy = topIdx(sc, 3, i => i < 12);
  // SnapKV：observation window（最後 4 個）對前 12 個的分數，max pooling 後選 6 個
  const snapRaw = [.1, .05, .12, .8, .1, .05, .05, .1, .08, .6, .12, .05];
  const snapKeep = new Set([2, 3, 4, 8, 9, 10]);
  // PyramidKV：6 層的預算（由下往上遞減）和每層 attention 的集中程度
  const pyr = [150, 128, 106, 84, 62, 40];
  // 每層 attention 分布：越上面越集中（總和 = 1）
  const dist = pyr.map((_, l) => { const e = Array.from({ length: 8 }, (_, j) => Math.exp(-((j - 3.5) ** 2) / (2 * (4 - l * .65) ** 2))), t = e.reduce((a, b) => a + b, 0); return e.map(v => v / t); });
  const avg = pyr.reduce((a, b) => a + b, 0) / pyr.length * .7;
  // Quest：6 頁，每頁的上限分數
  const ub = [.35, .9, .25, .4, .75, .3];
  const qPick = new Set([1, 4]);
  // 比較總覽：20 個 token（前 16 個是 prompt，後 4 個是 decode）
  const sc20 = [...sc, .3, .2, .4, .1];
  const H2O = topIdx(sc20, 4, i => i < 16);
  const keepCls = { k: "b attn", s: "b emb", r: "b mlp", w: "b norm", d: "b off", q: "b off dash" };
  const cmpRows = [
    ["完整 KV cache", i => "k"],
    ["只留最近視窗", i => i >= 14 ? "r" : "d"],
    ["StreamingLLM", i => i < 4 ? "s" : i >= 16 ? "r" : "d"],
    ["H2O", i => i >= 16 ? "r" : H2O.has(i) ? "k" : "d"],
    ["SnapKV", i => i >= 12 ? (i < 16 ? "w" : "r") : [3, 4, 9, 10].includes(i) ? "k" : "d"],
    ["DuoAttention（retrieval head）", i => "k"],
    ["DuoAttention（streaming head）", i => i < 4 ? "s" : i >= 16 ? "r" : "d"],
    ["Quest（這一步）", i => [4, 5, 6, 7, 16, 17, 18, 19].includes(i) ? "k" : "q"],
  ];
</script>

{#snippet tok(x, y, w, cls, label)}
  <rect {x} {y} width={w - 2} height="14" rx="2" class={cls} />
  <text x={x + (w - 2) / 2} y={y + 10.5} text-anchor="middle" class="m" opacity={cls.includes("off") ? .45 : 1}>{label}</text>
{/snippet}

{#snippet box(x, y, w, h, cls, title, a = "", b = "")}
  <rect {x} {y} width={w} height={h} rx="4" class={cls} />
  <text x={x + w / 2} y={y + 15} text-anchor="middle">{title}</text>
  {#if a}<text x={x + w / 2} y={y + 29} text-anchor="middle" class="m">{a}</text>{/if}
  {#if b}<text x={x + w / 2} y={y + 41} text-anchor="middle" class="m">{b}</text>{/if}
{/snippet}

{#snippet legend(y, items)}
  {#each items as [cls, label], k}
    <rect x={8 + k * 100} y={y - 8} width="10" height="10" rx="2" class={cls} /><text x={22 + k * 100} y={y} class="m">{label}</text>
  {/each}
{/snippet}

{#if name === "kv-evict"}
  <Figure title="預算固定，依分數決定留下誰" viewBox="0 0 320 128"
    caption="16 個 token 的 KV cache 只准留 $B=6$ 個。每個方法先替 token 打分數（長條），留下分數最高的 6 個（紫），其餘的 K、V 直接刪掉（灰）。分數可以只看位置（StreamingLLM）、看過去累積被注意多少（H2O），或看問題注意哪裡（SnapKV）">
    <text x="8" y="12" class="m">分數</text>
    {#each sc as v, i}
      <rect x={18 + i * 18} y={64 - v * 46} width="14" height={v * 46} rx="1" fill={keepTop.has(i) ? "var(--attn)" : "var(--line)"} />
      {@render tok(17 + i * 18, 70, 18, keepTop.has(i) ? "b attn" : "b off", i + 1)}
    {/each}
    <text x="8" y="102" class="m">保留 6 個，刪掉 10 個：KV cache 不再隨長度成長</text>
    {@render legend(122, [["b attn", "留下"], ["b off", "刪掉"]])}
  </Figure>

{:else if name === "streaming-llm"}
  <Figure title="只留最近的會崩壞，加上開頭幾個 token 就穩定" viewBox="0 0 320 146"
    caption="只留最近 6 個 token 時，最前面的 token 一被丟掉，模型就失去原本用來「放多餘注意力」的地方（attention sink），輸出開始亂掉。StreamingLLM 永遠保留開頭 4 個 token，再加最近的視窗，cache 固定 10 個 token，可以一直生成下去">
    {#each [["完整 KV cache：全部保留，隨長度一直變大", i => "b attn"], ["只留最近 6 個：開頭被丟掉，輸出崩壞", i => i >= 10 ? "b mlp" : "b off"], ["StreamingLLM：開頭 4 個（sink）＋ 最近 6 個", i => i < 4 ? "b emb" : i >= 10 ? "b mlp" : "b off"]] as [lab, f], r}
      <text x="8" y={14 + r * 40} class="m">{lab}</text>
      {#each Array(N) as _, i}{@render tok(8 + i * 19, 20 + r * 40, 19, f(i), i + 1)}{/each}
    {/each}
    {@render legend(140, [["b emb", "attention sink"], ["b mlp", "最近視窗"], ["b off", "丟掉"]])}
  </Figure>

{:else if name === "h2o"}
  <Figure title="累積被注意的分數，留下重要的 token 和最近的 token" viewBox="0 0 320 140"
    caption="每生成一步，就把這一步每個 token 拿到的 attention 機率加到它的累積分數上（長條）。cache 滿了就丟累積分數最低的。最近 4 個 token 才剛出現、還沒機會累積分數，所以一律保留（綠）。重要的 token（heavy hitter，紫）留下，其餘刪掉">
    <text x="8" y="12" class="m">累積 attention 分數</text>
    {#each sc as v, i}
      {#if i < 12}<rect x={10 + i * 19} y={66 - v * 46} width="15" height={v * 46} rx="1" fill={heavy.has(i) ? "var(--attn)" : "var(--line)"} />{/if}
      {@render tok(8 + i * 19, 72, 19, i >= 12 ? "b mlp" : heavy.has(i) ? "b attn" : "b off", i + 1)}
    {/each}
    <path d="M 236 92 v 5 h 74 v -5" class="ln" /><text x="273" y="108" text-anchor="middle" class="m">最近 4 個：一律保留</text>
    <text x="8" y="108" class="m">heavy hitter：分數最高的 3 個</text>
    {@render legend(132, [["b attn", "heavy hitter"], ["b mlp", "最近的 token"], ["b off", "刪掉"]])}
  </Figure>

{:else if name === "snapkv"}
  <Figure title="用 prompt 結尾的問題挑出要留下的段落" viewBox="0 0 320 150"
    caption="prefill 結束時，拿 prompt 最後 4 個 token（observation window，通常就是問題）的 query，對前面每個 token 算 attention（長條）。分數做 max pooling 後，被選中的 token 連同左右鄰居一起留下，句子不會被切碎。每個 head 各自挑；之後 decode 產生的 token 全部保留">
    <text x="8" y="12" class="m">問題對前文的 attention</text>
    {#each Array(N) as _, i}
      {#if i < 12}<rect x={10 + i * 19} y={60 - snapRaw[i] * 40} width="15" height={snapRaw[i] * 40} rx="1" fill={snapRaw[i] > .5 ? "var(--attn)" : "var(--line)"} />{/if}
      {@render tok(8 + i * 19, 66, 19, i >= 12 ? "b norm" : "b", i + 1)}
    {/each}
    <path d="M 236 86 v 5 h 74 v -5" class="ln" /><text x="273" y="100" text-anchor="middle" class="m">observation window</text>
    <text x="8" y="100" class="m">壓縮後（pooling 讓鄰居一起留）</text>
    {#each Array(N) as _, i}{@render tok(8 + i * 19, 106, 19, i >= 12 ? "b norm" : snapKeep.has(i) ? "b attn" : "b off", i + 1)}{/each}
    <text x="8" y="140" class="m">之後 decode 的 token：全部保留，不再壓縮</text>
  </Figure>

{:else if name === "pyramidkv"}
  <Figure title="下面的層多留，上面的層少留" viewBox="0 0 320 150"
    caption="靠近輸入的層注意力很分散（右邊的分布很平），刪一點就損失很多；越上面的層越集中在少數 token（分布很尖），留少少的就夠。PyramidKV 讓預算由下往上遞減，總數和每層平均（虛線）一樣">
    {#each pyr as w, l}
      {@const y = 122 - l * 20}
      {@const ww = w * .7}
      <text x="8" y={y + 11} class="m">第 {l + 1} 層</text>
      <rect x={126 - ww / 2} y={y} width={ww} height="15" rx="2" class="b attn" />
      {#each Array(8) as _, j}
        {@const p = dist[l][j]}
        <rect x={230 + j * 10} y={y + 16 - p * 34} width="8" height={p * 34} fill="var(--mlp)" fill-opacity=".7" />
      {/each}
    {/each}
    <line x1={126 - avg / 2} y1="18" x2={126 - avg / 2} y2="140" class="ln dash" />
    <line x1={126 + avg / 2} y1="18" x2={126 + avg / 2} y2="140" class="ln dash" />
    <text x="126" y="12" text-anchor="middle" class="m">每層的 KV 預算</text>
    <text x="270" y="12" text-anchor="middle" class="m">attention 分布</text>
  </Figure>

{:else if name === "quest"}
  <Figure title="全部保留，每一步只讀最相關的幾頁" viewBox="0 0 320 140"
    caption="KV cache 分成頁（這裡每頁 4 個 token），每頁多存 key 在每個維度的最小、最大值。目前的 query 用它們算出「這一頁最多可能多相關」的上限（長條），只讀上限最高的 2 頁（紫）。其他頁還在記憶體裡（虛線），下一步換了 query 可能就會被選到">
    <text x="8" y="12" class="m">上限分數 ub(頁)</text>
    {#each ub as v, p}
      {@const x = 12 + p * 50}
      <rect x={x + 12} y={58 - v * 40} width="22" height={v * 40} rx="1" fill={qPick.has(p) ? "var(--attn)" : "var(--line)"} />
      {#each Array(4) as _, j}<rect x={x + j * 11} y="66" width="10" height="14" rx="2" class={qPick.has(p) ? "b attn" : "b off dash"} />{/each}
      <text x={x + 22} y="94" text-anchor="middle" class="m">第 {p + 1} 頁</text>
      <text x={x + 22} y="106" text-anchor="middle" class="m" opacity=".8">min / max</text>
    {/each}
    <text x="8" y="128" class="m">讀 2 頁 = 8 個 token；24 個 token 都還留在 KV cache</text>
  </Figure>

{:else if name === "prefix-evict"}
  <Figure title="只丟沒人在用的樹葉，最久沒用的先丟" viewBox="0 0 320 134"
    caption="prefix 快取存成前綴樹。正在跑的請求用到的路徑（紫）有引用計數，不能丟。要空出空間時，只從沒人用的樹葉裡挑最久沒被用到的（LRU）：先丟 20 分鐘前的「文件 B」，再丟 10 分鐘前的「問題 1」。丟中間的節點會讓後面的分支全部失效，所以從樹葉開始">
    {@render box(4, 47, 92, 46, "b attn", "system prompt", "使用中", "不能丟")}
    {@render box(112, 20, 80, 46, "b attn", "文件 A", "使用中", "不能丟")}
    {@render box(112, 84, 80, 46, "b off dash", "文件 B", "20 分鐘前沒人用", "① 先丟")}
    {@render box(222, 2, 86, 46, "b off dash", "問題 1", "10 分鐘前沒人用", "② 再丟")}
    {@render box(222, 58, 86, 46, "b attn", "問題 2", "使用中", "不能丟")}
    <path d="M 96 70 C 104 70 104 43 112 43" class="ln" /><path d="M 96 70 C 104 70 104 107 112 107" class="ln" />
    <path d="M 192 43 C 206 43 206 25 222 25" class="ln" /><path d="M 192 43 C 206 43 206 81 222 81" class="ln" />
  </Figure>

{:else if name === "kv-preempt"}
  <Figure title="KV cache 不夠時，暫停最晚進來的請求" viewBox="0 0 320 146"
    caption="A、B、C 三個請求把 GPU 的 block 用光了，A 還要再一個 block。排程器暫停最晚進來的 C：swap 把 C 的 KV cache 搬到 CPU 記憶體，輪到時再搬回來；recompute 直接丟掉，輪到時把 prompt 和已經生成的 token 當成新的 prompt 重新 prefill。prefill 很有效率，多數情況重算反而比較快">
    <text x="8" y="12" class="m">GPU 上的 KV block</text>
    {#each ["A", "A", "B", "B", "B", "C", "C", "C"] as r, i}
      <rect x={8 + i * 26} y="18" width="24" height="18" rx="2" class={r === "A" ? "b attn" : r === "B" ? "b mlp" : "b emb"} />
      <text x={20 + i * 26} y="31" text-anchor="middle" class="m">{r}</text>
    {/each}
    <text x="222" y="31" class="m">← A 還要 1 個</text>
    <path d="M 176 38 v 16" class="arr" /><text x="184" y="52" class="m">暫停 C</text>
    {@render box(8, 64, 148, 50, "b mlp", "swap", "C 的 KV → CPU 記憶體", "輪到時搬回 GPU")}
    {@render box(166, 64, 148, 50, "b emb", "recompute", "C 的 KV 直接丟掉", "輪到時重新 prefill")}
    <text x="82" y="130" text-anchor="middle" class="m">成本：來回搬 2 次 KV（PCIe）</text>
    <text x="240" y="130" text-anchor="middle" class="m">成本：prompt + 已生成重算一次</text>
  </Figure>

{:else if name === "kv-tier-policy"}
  <Figure title="什麼時候寫到下一層、什麼時候讀回來" viewBox="0 0 320 168"
    caption="write-through：KV 一算好就複製一份到 CPU 記憶體，GPU 要淘汰時直接丟，不用等。write-back：平常不寫，GPU 淘汰的那一刻才寫下去，省頻寬但淘汰時要等。selective 只寫命中過幾次的熱門前綴。讀取時，請求還在排隊就先把命中的 KV 從 SSD 讀到 CPU（prefetch），輪到它時只剩最後一段要搬">
    {#each [["write-through", "算好就複製", "淘汰：直接丟"], ["write-back", "淘汰時才寫", "淘汰：要等寫完"]] as [nm, a, b], p}
      {@const x = 8 + p * 158}
      <text x={x + 74} y="12" text-anchor="middle">{nm}</text>
      {@render box(x, 20, 64, 26, "b attn", "GPU")}
      {@render box(x, 66, 64, 26, "b mlp", "CPU")}
      {@render box(x, 112, 64, 26, "b emb", "SSD")}
      <path d="M {x + 32} 46 V 64" class="arr" />
      <text x={x + 70} y="56" class="m">{a}</text>
      <text x={x + 70} y="38" class="m">{b}</text>
      <path d="M {x + 32} 92 V 110" class="arr dash" /><text x={x + 70} y="104" class="m">冷的再往下</text>
    {/each}
    <text x="8" y="160" class="m">讀取：請求還在排隊就先 prefetch（SSD → CPU），輪到時再搬進 GPU</text>
  </Figure>

{:else if name === "cache-routing"}
  <Figure title="把請求送到已經存有它開頭的機器" viewBox="0 0 320 132"
    caption="使用者 X 的第 3 輪對話，開頭就是前兩輪的內容，只存在伺服器 1 的 prefix 快取裡。輪流分配（虛線）可能送到伺服器 2，命中 0 個 token，要全部重算。Cache-aware router 估計每台能命中多長，同時看負載，選伺服器 1，只需 prefill 新的問題">
    {@render box(6, 44, 70, 44, "b norm", "router", "命中長度", "＋ 負載")}
    <text x="41" y="22" text-anchor="middle" class="m">X 的第 3 輪</text><path d="M 41 26 V 42" class="arr" />
    {#each [["伺服器 1", "存有：X 的前兩輪", .55, "b attn"], ["伺服器 2", "存有：Y 的對話", .35, "b off"], ["伺服器 3", "存有：system prompt", .25, "b off"]] as [nm, has, load, cls], i}
      {@const y = 6 + i * 42}
      <rect x="150" y={y} width="164" height="36" rx="4" class={cls} />
      <text x="158" y={y + 15}>{nm}</text><text x="158" y={y + 29} class="m">{has}</text>
      <rect x="262" y={y + 8} width="44" height="6" fill="var(--line)" /><rect x="262" y={y + 8} width={44 * load} height="6" fill="var(--mlp)" />
      <text x="284" y={y + 28} text-anchor="middle" class="m">負載</text>
    {/each}
    <path d="M 76 60 C 110 60 110 24 148 24" class="arr" stroke-width="2" /><text x="122" y="14" text-anchor="middle" class="m">命中 2k</text>
    <path d="M 76 72 C 110 72 110 66 148 66" class="arr dash" /><text x="112" y="84" text-anchor="middle" class="m">輪流：命中 0</text>
  </Figure>

{:else if name === "cmp-kv-evict"}
  <Figure tall viewBox="0 0 480 224"
    caption="同樣 20 個 token（前 16 個是 prompt，後 4 個是 decode 產生的），各方法留下哪些。只留最近視窗和 StreamingLLM 只看位置；H2O、SnapKV 依 attention 分數挑；DuoAttention 依 head 決定；Quest 全部保留（虛線），每一步只讀相關的幾頁">
    <text x="168" y="12" class="m">prompt（1–16）</text><text x="444" y="12" text-anchor="middle" class="m">decode</text>
    {#each cmpRows as [lab, f], r}
      <text x="8" y={30 + r * 21} class="m">{lab}</text>
      {#each Array(20) as _, i}
        <rect x={168 + i * 15 + (i >= 16 ? 6 : 0)} y={20 + r * 21} width="13" height="14" rx="2" class={keepCls[f(i)]} />
      {/each}
    {/each}
    {#each [["b attn", "留下"], ["b emb", "attention sink"], ["b mlp", "最近的 / decode"], ["b norm", "observation window"], ["b off", "刪掉"], ["b off dash", "留著，這一步不讀"]] as [cls, label], k}
      {@const lx = 8 + (k % 3) * 160}
      {@const ly = 202 + Math.floor(k / 3) * 15}
      <rect x={lx} y={ly - 9} width="10" height="10" rx="2" class={cls} /><text x={lx + 14} y={ly} class="m">{label}</text>
    {/each}
  </Figure>

{:else if name === "cmp-kv-storage"}
  <Figure tall viewBox="0 0 480 176"
    caption="一個請求的 KV cache 從進來到被淘汰，每一步都有一個策略：先挑命中最多的機器、重用相同開頭、其餘按需配置 block；生成中不夠就搶占；做完後留在 prefix 快取，滿了依 LRU 淘汰，再搬到 CPU 或 SSD；之後再命中時從下層讀回，不用重新 prefill">
    {@render box(5, 18, 110, 50, "b norm", "1 選機器", "cache-aware routing", "命中多、負載低")}
    {@render box(125, 18, 110, 50, "b attn", "2 查 prefix 快取", "相同開頭直接重用", "prefix caching")}
    {@render box(245, 18, 110, 50, "b attn", "3 配置 block", "其餘的按需配置", "PagedAttention")}
    {@render box(365, 18, 110, 50, "b emb", "4 生成", "block 不夠就搶占", "swap / recompute")}
    {@render box(365, 116, 110, 50, "b mlp", "5 請求結束", "KV 先不釋放", "留在 prefix 快取")}
    {@render box(245, 116, 110, 50, "b mlp", "6 GPU 滿了", "丟沒人用的樹葉", "LRU 淘汰")}
    {@render box(125, 116, 110, 50, "b off", "7 搬到下一層", "CPU 記憶體、SSD", "write-through / back")}
    {@render box(5, 116, 110, 50, "b off", "8 再次命中", "從下層讀回 GPU", "prefetch")}
    <path d="M 115 43 H 123" class="arr" /><path d="M 235 43 H 243" class="arr" /><path d="M 355 43 H 363" class="arr" />
    <path d="M 420 68 V 114" class="arr" />
    <path d="M 365 141 H 357" class="arr" /><path d="M 245 141 H 237" class="arr" /><path d="M 125 141 H 117" class="arr" />
    <path d="M 60 116 C 60 92 180 96 180 70" class="arr" />
    <text x="190" y="98" class="m">不用重新 prefill</text>
  </Figure>
{/if}
