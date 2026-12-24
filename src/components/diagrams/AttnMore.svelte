<!-- 其他 attention 變化：Selective、MTA、Linformer、Performer、Reformer、Hyena、log-linear、Infini-attention、TTT / Titans -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  let { name } = $props();
  const range = n => Array.from({ length: n }, (_, i) => i);
  // MTA：兩個 head 的分數，合併後附近同時高的位置
  const h1 = [.1, .9, .1, .1, .1, .8, .1, .1, .1], h2 = [.1, .1, .1, .1, .1, .1, .85, .1, .9];
  const mix = range(9).map(i => { const near = h => Math.max(h[i - 1] ?? 0, h[i], h[i + 1] ?? 0); return near(h1) * near(h2); });
  const buckets = [0, 1, 2, 0, 1, 1, 2, 0];
  const bc = ["b attn", "b mlp", "b norm"];
  const kern = range(40).map(i => `${i ? "L" : "M"}${(126 + i * 1.8).toFixed(1)} ${(34 - Math.exp(-i / 14) * Math.cos(i / 3.2) * 16).toFixed(1)}`).join(" ");
  const segs = [["1 個月", 8], ["1 週", 4], ["昨天", 2], ["今天", 1]];
  const surprise = [.2, .15, .9, .55, .2, .15, .1, .7, .4];
</script>

{#snippet cell(x, y, w, h, cls, t = "")}
  <rect {x} {y} width={w} height={h} rx="3" class={cls} />
  {#if t !== ""}<text x={x + w / 2} y={y + h / 2 + 3.2} text-anchor="middle" class="m">{t}</text>{/if}
{/snippet}

{#if name === "selective-attn"}
  <Figure title="看過就貼便條，後面不用再看" viewBox="0 0 320 126" caption="「馬」已經把「歐」「巴」的意思合進來，就在它們上面貼遮蔽的便條（上方的箭頭）。之後的「在」再看前文時，這兩個字（虛線）幾乎分不到注意力，權重集中在還有用的字（紫）">
    {#each [["昨天", 1], ["歐", 0], ["巴", 0], ["馬", 1], ["在", 2]] as [t, k], i}{@render cell(22 + i * 58, 48, 44, 22, k === 0 ? "b off dash" : k === 2 ? "b emb" : "b attn", t)}{/each}
    <path d="M 214 48 C 206 12 112 12 104 45" class="arr" /><path d="M 214 48 C 208 26 170 26 162 45" class="arr" /><text x="158" y="12" text-anchor="middle" class="m">已經讀進「馬」了</text>
    <path d="M 276 70 C 268 98 224 98 218 73" fill="none" stroke="var(--attn)" stroke-width="2.4" /><path d="M 276 70 C 262 126 60 126 46 73" fill="none" stroke="var(--attn)" stroke-width="1.6" />
    <text x="160" y="124" text-anchor="middle" class="m">「在」的注意力</text>
  </Figure>
{:else if name === "mta"}
  <Figure title="找「兩個都在附近」的位置" viewBox="0 0 320 130" caption="每一格是一個 token。head 1 找到愛麗絲，head 2 找到兔子。把相鄰的分數和兩個 head 合在一起後（橘），只有兩者相鄰的地方分數高，單獨出現的地方不會被選到">
    {#each [["head 1：愛麗絲", h1, "var(--attn)"], ["head 2：兔子", h2, "var(--attn)"], ["合併後", mix, "var(--mlp)"]] as [t, h, c], r}
      <text x="80" y={26 + r * 42} text-anchor="end" class="m">{t}</text>
      {#each h as v, i}<rect x={88 + i * 25} y={10 + r * 42} width="22" height="22" rx="2" fill={c} fill-opacity={v} stroke={c} stroke-width=".7" />{/each}
    {/each}
    <path d="M 38 78 V 90" class="arr" /><text x="200" y="85" text-anchor="middle" class="m">沿著位置和 head 卷積</text>
  </Figure>
{:else if name === "linformer"}
  <Figure title="先濃縮成幾條重點，再讀" viewBox="0 0 320 128" caption="12 個位置的 K、V 乘上學到的矩陣 $E$，壓成 3 個代表位置（橘）。每個 query（藍）只要看 3 個，分數表從 12 × 12 變成 12 × 3">
    <text x="22" y="10" text-anchor="middle" class="m">K、V</text>
    {#each range(12) as i}{@render cell(10, 14 + i * 9, 24, 7, "b attn")}{#each range(3) as j}<line x1="34" y1={17.5 + i * 9} x2="98" y2={43 + j * 24} stroke="var(--edge)" stroke-width=".5" stroke-opacity=".6" />{/each}{/each}
    <Tex x={68} y={16} anchor="middle" tex={String.raw`E`} />
    {#each range(3) as j}{@render cell(100, 36 + j * 24, 28, 14, "b mlp")}{/each}
    <path d="M 132 67 H 172" class="arr" />
    {#each range(12) as i}{@render cell(184, 14 + i * 9, 14, 7, "b emb")}{#each range(3) as j}{@render cell(204 + j * 14, 14 + i * 9, 12, 7, "b mlp")}{/each}{/each}
    <text x="191" y="10" text-anchor="middle" class="m">Q</text><text x="256" y="64" class="m">12 × 3 的</text><text x="256" y="76" class="m">分數表</text>
  </Figure>
{:else if name === "performer"}
  <Figure title="先加總，再查詢" viewBox="0 0 320 132" caption="上：softmax 要先算出 6 × 6 的分數表。下：把 q、k 換成 $\phi(q)$、$\phi(k)$ 之後，可以先把所有 $\phi(k)$ 和 $v$ 合成一個小矩陣（橘），大小和長度無關，每個 query 再去讀">
    <text x="8" y="36" class="m">softmax</text>{@render cell(68, 8, 14, 46, "b emb", "Q")}{@render cell(90, 24, 46, 14, "b attn", "K")}<path d="M 142 31 H 164" class="arr" />
    {#each range(6) as i}{#each range(6) as j}<rect x={170 + j * 8} y={7 + i * 8} width="7" height="7" class="b off" />{/each}{/each}<text x="228" y="34" class="m">6 × 6，隨長度變大</text>
    <line x1="8" y1="64" x2="312" y2="64" stroke="var(--line)" />
    <text x="8" y="102" class="m">Performer</text>{@render cell(68, 91, 46, 14, "b attn", "φ(K)")}{@render cell(120, 75, 14, 46, "b attn", "V")}<path d="M 138 98 H 164" class="arr" />{@render cell(170, 86, 24, 24, "b mlp")}
    <text x="182" y="124" text-anchor="middle" class="m">固定大小</text><path d="M 198 98 H 226" class="arr" /><text x="230" y="101" class="m">每個 φ(q) 來讀</text>
  </Figure>
{:else if name === "reformer"}
  <Figure title="同一桶的才互相看" viewBox="0 0 320 122" caption="上排是原本的順序，顏色是雜湊的結果，相似的 token 顏色相同。下排依桶排序後，每個 token 只在自己的桶（框）裡做 attention，不用和全部比較">
    {#each buckets as b, i}{@render cell(20 + i * 36, 10, 28, 20, bc[b], "t" + (i + 1))}{/each}
    {#each buckets.map((b, i) => [b, i]).sort((a, b) => a[0] - b[0] || a[1] - b[1]) as [b, i], p}
      <line x1={34 + i * 36} y1="30" x2={34 + p * 36} y2="72" stroke="var(--edge)" stroke-width=".9" />{@render cell(20 + p * 36, 74, 28, 20, bc[b], "t" + (i + 1))}{/each}
    {#each [[0, 3], [3, 3], [6, 2]] as [s, n], b}<rect x={16 + s * 36} y="70" width={n * 36} height="28" rx="4" class="ln" /><text x={16 + s * 36 + n * 18} y="112" text-anchor="middle" class="m">桶 {b + 1}</text>{/each}
  </Figure>
{:else if name === "hyena"}
  <Figure title="長卷積和 gate 交替" viewBox="0 0 320 124" caption="輸入先和一條跟序列一樣長的 kernel 做卷積（紫，把前文混進來），再逐元素乘上由輸入算出的 gate（橘，依內容決定要留多少）。這兩步重複幾次">
    {@render cell(8, 24, 48, 22, "b emb", "輸入")}<path d="M 58 35 H 112" class="arr" />
    <rect x="116" y="10" width="90" height="48" rx="4" class="b attn" /><path d={kern} fill="none" stroke="var(--attn)" stroke-width="1.6" /><text x="161" y="70" text-anchor="middle" class="m">長卷積</text>
    <path d="M 208 35 H 234" class="arr" /><circle cx="244" cy="35" r="9" class="b" /><text x="244" y="38.6" text-anchor="middle">⊙</text><path d="M 254 35 H 280" class="arr" /><text x="298" y="38.5" text-anchor="middle" class="m">輸出</text>
    <path d="M 32 46 V 98 H 112" class="arr" />{@render cell(116, 87, 90, 22, "b mlp", "投影成 gate")}<path d="M 208 98 H 244 V 47" class="arr" />
  </Figure>
{:else if name === "log-linear"}
  <Figure title="越近分得越細" viewBox="0 0 320 112" caption="15 個 token 的前文切成 8、4、2、1 四段，每段壓成一個狀態（紫）。目前的 query（藍）從 4 個狀態各讀一次。長度加倍，也只多一個狀態">
    {#each segs as [t, n], i}{@const s = [0, 8, 12, 14][i]}
      {#each range(n) as j}{@render cell(10 + (s + j) * 17, 10, 14, 14, "b")}{/each}
      <path d="M {8 + (s + n / 2) * 17} 26 V 42" class="arr" />{@render cell([44, 138, 200, 243][i], 44, [68, 52, 34, 22][i], 18, "b attn", "S" + "₃₂₁₀"[i])}
      <path d="M {[78, 164, 217, 254][i]} 62 L {[262, 270, 278, 286][i]} 86" class="ln" />
    {/each}
    {@render cell(256, 87, 40, 18, "b emb", "query")}<text x="20" y="100" class="m">遠 → 近</text>
  </Figure>
{:else if name === "infini-attn"}
  <Figure title="手上這段仔細看，前面的查摘要簿" viewBox="0 0 320 136" caption="目前這一段用一般 attention（紫）。前面幾段讀完後寫進固定大小的記憶 $M$（橘），現在用同一個 query 去讀。最後用每個 head 自己學到的 $\beta$ 決定兩邊各佔多少">
    {#each ["段 1", "段 2", "段 3"] as t, i}{@render cell(10 + i * 48, 10, 42, 18, "b off", t)}<path d="M {31 + i * 48} 28 L {62 + i * 16} 58" class="arr" />{/each}
    {@render cell(166, 10, 80, 18, "b emb", "目前這一段")}
    {@render cell(40, 60, 76, 26, "b mlp", "記憶 M")}{@render cell(166, 60, 80, 26, "b attn", "一般 attention")}<path d="M 206 28 V 57" class="arr" /><path d="M 166 24 C 140 30 140 60 120 70" class="arr" />
    <path d="M 78 86 V 112 H 134" class="arr" /><path d="M 206 86 V 112 H 176" class="arr" />{@render cell(137, 102, 36, 20, "b norm")}<Tex x={155} y={116} anchor="middle" tex={String.raw`\beta`} />
    <path d="M 155 122 V 134" class="arr" />
  </Figure>
{:else if name === "ttt-state"}
  <Figure title="邊讀邊訓練一個小模型" viewBox="0 0 320 118" caption="每讀一段（藍），就用它出一個小題目，算出梯度，更新記憶網路的權重 $W$（橘）。讀完之後，前文的內容就在 $W$ 裡，query 直接問它就好">
    {#each range(3) as i}
      {@render cell(24 + i * 84, 10, 44, 18, "b emb", "段 " + (i + 1))}<path d="M {46 + i * 84} 28 V 52" class="arr" /><text x={51 + i * 84} y="43" class="m">梯度</text>
      {@render cell(20 + i * 84, 54, 52, 24, "b mlp")}<Tex x={46 + i * 84} y={70} anchor="middle" tex={"W_" + (i + 1)} /><path d="M {74 + i * 84} 66 H {i < 2 ? 100 + i * 84 : 268}" class="arr" />
    {/each}
    <text x="290" y="69" text-anchor="middle" class="m">回答</text>{@render cell(266, 94, 48, 18, "b emb", "query")}<path d="M 290 94 V 76" class="arr" />
  </Figure>
{:else if name === "titans"}
  <Figure title="越意外，記得越深" viewBox="0 0 320 122" caption="Titans 用梯度的大小當作意外程度（長條）。第 3 段出乎意料，寫入最多（橘）；因為有動量，緊接著的第 4 段也會多記一點。沒有新意的內容幾乎不寫，舊的記憶則慢慢淡掉">
    {#each surprise as v, i}<rect x={34 + i * 30} y={92 - v * 72} width="22" height={v * 72} fill={v > .35 ? "var(--mlp)" : "var(--edge)"} /><text x={45 + i * 30} y="105" text-anchor="middle" class="m">{i + 1}</text>{/each}
    <line x1="28" y1="92.5" x2="306" y2="92.5" class="ln" /><text x="105" y="20" text-anchor="middle" class="m">意外</text><text x="146" y="46" text-anchor="middle" class="m">動量</text>
    <text x="22" y="62" text-anchor="middle" class="m">寫入</text><text x="165" y="119" text-anchor="middle" class="m">讀到第幾段</text>
  </Figure>
{/if}
