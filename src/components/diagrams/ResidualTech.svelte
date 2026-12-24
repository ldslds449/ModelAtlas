<!-- Residual 的變化：Hyper-Connections、AttnRes、DenseFormer、value residual、縮放、stochastic depth、highway、LAuReL；cmp-residual-types 是比較表的總覽 -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  let { name } = $props();
  const range = n => Array.from({ length: n }, (_, i) => i);
  // DWA 權重：第 l 層讀第 i 層
  const dwa = [[1], [.2, .8], [.1, .2, .7], [.3, .1, .1, .5], [.2, .1, .1, .2, .4]];
  const alpha = [.12, .05, .48, .08, .27];
  const drop = [[], [2, 5], [4], [3, 5]];
</script>

{#snippet cell(x, y, w, h, cls, t = "")}
  <rect {x} {y} width={w} height={h} rx="3" class={cls} />
  {#if t !== ""}<text x={x + w / 2} y={y + h / 2 + 3.2} text-anchor="middle" class="m">{t}</text>{/if}
{/snippet}
{#snippet plus(x, y)}<circle cx={x} cy={y} r="6" class="b" /><text {x} y={y + 3.4} text-anchor="middle">+</text>{/snippet}

{#if name === "hyper-conn"}
  <Figure title="讀、混合、寫" viewBox="0 0 320 138" caption={String.raw`4 條 stream（青）由左往右。$H_{pre}$ 把 4 條加權合成一個輸入，交給 attention 或 FFN（紫）；$H_{res}$ 讓 4 條互相混合（中間的交叉線）；$H_{post}$ 決定輸出要寫多少到每一條`}>
    {#each range(4) as i}
      {@render cell(10, 58 + i * 18, 40, 12, "b norm")}{@render cell(270, 58 + i * 18, 40, 12, "b norm")}
      {#each range(4) as j}<line x1="50" y1={64 + i * 18} x2="196" y2={64 + j * 18} stroke="var(--norm)" stroke-width={i === j ? 1.8 : .6} stroke-opacity={i === j ? .9 : .45} />{/each}
      <circle cx="202" cy={64 + i * 18} r="5" class="b" /><path d="M 207 {64 + i * 18} H 266" class="arr" />
    {/each}
    <path d="M 30 58 V 26 H 92" class="arr" />{@render cell(96, 14, 72, 24, "b attn", "attention / FFN")}<path d="M 168 26 H 202 V 57" class="arr" />
    <Tex x={52} y={20} anchor="middle" tex={String.raw`H_{pre}`} /><Tex x={222} y={34} anchor="middle" tex={String.raw`H_{post}`} /><Tex x={122} y={54} anchor="middle" tex={String.raw`H_{res}`} />
  </Figure>
{:else if name === "attnres"}
  <Figure title="沿著深度做 attention" viewBox="0 0 320 136" caption="第 5 個 sub-block 用自己的 query 和 embedding、前面 4 份輸出比對，長條是 softmax 後的權重，加起來是 1。這裡第 2 份（48%）最重要；一般的 residual 則是每份都用一樣的比重">
    {#each alpha as a, i}
      {@render cell(16 + i * 42, 96, 34, 20, "b emb", i ? "第 " + i + " 份" : "embed")}
      <rect x={24 + i * 42} y={84 - a * 100} width="18" height={a * 100} fill="var(--attn)" /><text x={33 + i * 42} y={79 - a * 100} text-anchor="middle" class="m">{Math.round(a * 100)}%</text>
    {/each}
    <line x1="14" y1="84.5" x2="222" y2="84.5" stroke="var(--line)" /><path d="M 224 60 H 252" class="arr" />
    {@render cell(256, 48, 58, 24, "b attn", "sub-block 5")}<text x="285" y="90" text-anchor="middle" class="m">query 在這裡</text><text x="120" y="130" text-anchor="middle" class="m">前面每一份輸出</text>
  </Figure>
{:else if name === "attnres-block"}
  <Figure title="每個區塊只留一份總和" viewBox="0 0 320 128" caption="12 層分成 3 個區塊。區塊裡面照常累加，做完只保留總和（青）。後面的層只要從 embedding、2 份已完成的總和、目前累加到一半的結果中挑選，而不是全部 12 份">
    {#each range(3) as b}
      {#each range(4) as l}{@render cell(48 + b * 88 + l * 19, 16, 16, 22, b === 2 && l > 1 ? "b off dash" : "b attn", b * 4 + l + 1)}{/each}
      <path d="M {85 + b * 88} 40 V 58" class="arr" />{@render cell(54 + b * 88, 60, 62, 18, b === 2 ? "b norm dash" : "b norm", b === 2 ? "累加中" : "區塊 " + (b + 1))}
    {/each}
    {@render cell(4, 60, 38, 18, "b emb", "embed")}
    {#each [23, 85, 173, 261] as x}<line x1={x} y1="78" x2={x} y2="90" class="ln" />{/each}<line x1="23" y1="90" x2="261" y2="90" class="ln" /><path d="M 129 90 V 102" class="arr" />
    {@render cell(104, 104, 50, 20, "b attn", "第 11 層")}<text x="160" y="117.5" class="m">依內容決定各讀多少</text>
  </Figure>
{:else if name === "denseformer"}
  <Figure title="每層對前面各版的固定比重" viewBox="0 0 320 146" caption="一列是一層要讀的內容，一欄是更早的某一層（0 是 embedding）。顏色越深、比重越大。左上到右下的對角線是「上一層」，一般的模型只用它；DenseFormer 還會用到很早的輸出">
    {#each dwa as r, l}
      <text x="92" y={32 + l * 22} text-anchor="end" class="m">第 {l + 1} 層讀</text>
      {#each r as v, i}<rect x={100 + i * 34} y={18 + l * 22} width="31" height="19" rx="2" fill="var(--norm)" fill-opacity={v * .75} stroke="var(--norm)" stroke-width=".7" /><text x={115.5 + i * 34} y={31 + l * 22} text-anchor="middle" class="m" style="fill:var(--fg)">{v}</text>{/each}
    {/each}
    {#each range(5) as i}<text x={115.5 + i * 34} y="12" text-anchor="middle" class="m">{i}</text>{/each}
    <text x="184" y="141" text-anchor="middle" class="m">比重是示意，訓練後固定不變</text>
  </Figure>
{:else if name === "value-residual"}
  <Figure title="第 1 層的 value 直達每一層" viewBox="0 0 320 128" caption="第 1 層的 V（橘）除了自己用，也直接送到後面每一層，和那一層自己的 V（紫）加權相加。原本的 residual（底下的線）仍然存在">
    {#each range(4) as i}
      {@render cell(16 + i * 78, 72, 60, 24, "b attn", i === 3 ? "第 L 層" : "第 " + (i + 1) + " 層")}
      {#if i < 3}<path d="M {76 + i * 78} 84 H {91 + i * 78}" class="arr" />{/if}
      {@render cell(36 + i * 78, 44, 20, 16, i ? "b attn" : "b mlp", i ? "V" : "V₁")}<path d="M {46 + i * 78} 60 V 70" class="arr" />
      {#if i}<path d="M {46 + i * 78} 20 V 42" class="arr" />{/if}
    {/each}
    <path d="M 46 44 V 20 H 280" fill="none" stroke="var(--mlp)" stroke-width="1.8" /><Tex x={170} y={15} anchor="middle" tex={String.raw`\lambda V_1`} />
    <path d="M 6 112 H 312" class="arr" /><text x="160" y="124" text-anchor="middle" class="m">hidden 的 residual</text>
  </Figure>
{:else if name === "residual-scaling"}
  <Figure title="剛開始訓練時，每加一層就多一份雜訊" viewBox="0 0 320 130" caption="每一根是加到第幾層時 residual 的大小（示意）。左：倍率固定是 1，雜訊一直累積。右：倍率從接近 0 開始，主幹（青）幾乎不變，訓練後才慢慢打開每一層">
    {#each [["α = 1", 0], ["α 從 0 開始", 1]] as [t, m]}
      <text x={82 + m * 158} y="12" text-anchor="middle">{t}</text>
      {#each range(7) as i}{@const n = m ? 1.5 : Math.sqrt(1 + i * 2.2) * 15 - 15}
        <rect x={20 + m * 158 + i * 18} y="78" width="13" height="26" fill="var(--norm)" /><rect x={20 + m * 158 + i * 18} y={78 - n} width="13" height={n} fill="var(--mlp)" />{/each}
      <line x1={14 + m * 158} y1="104.5" x2={148 + m * 158} y2="104.5" class="ln" /><text x={82 + m * 158} y="118" text-anchor="middle" class="m">層數 →</text>
    {/each}
    <text x="24" y="36" class="m">橘：累積的雜訊</text>
  </Figure>
{:else if name === "stochastic-depth"}
  <Figure title="每次訓練，隨機跳過幾層" viewBox="0 0 320 124" caption="一列是一次訓練，實心（紫）是有執行的層，虛線是跳過、只走 residual 的層。越後面的層越常被跳過。推論時（最下面）全部的層都執行">
    {#each drop as d, r}{@const inf = r === 0}{@const y = inf ? 98 : 6 + (r - 1) * 28}
      <text x="52" y={y + 13} text-anchor="end" class="m">{inf ? "推論" : "第 " + r + " 次"}</text>
      <line x1="58" y1={y + 9} x2="306" y2={y + 9} class="ln" />
      {#each range(6) as l}{#if d.includes(l)}<rect x={64 + l * 41} {y} width="32" height="18" rx="3" class="b off dash" fill-opacity="0" />{:else}{@render cell(64 + l * 41, y, 32, 18, "b attn", l + 1)}{/if}{/each}
    {/each}
    <line x1="10" y1="90" x2="310" y2="90" stroke="var(--line)" />
  </Figure>
{:else if name === "highway"}
  <Figure title="有閘門的捷徑，和永遠打開的捷徑" viewBox="0 0 320 126" caption="左 Highway：gate（橘）決定 70% 用新的計算、30% 保留原本的輸入，兩邊加起來是 100%。右 ResNet：沒有 gate，原本的輸入 100% 通過，新的計算直接加上去">
    <text x="80" y="12" text-anchor="middle">Highway</text><text x="240" y="12" text-anchor="middle">ResNet</text>
    {#each [0, 160] as x0, m}
      {@render cell(x0 + 8, 56, 26, 22, "b emb", "x")}
      <path d="M {x0 + 21} 56 V 36 H {x0 + 48}" class="arr" />{@render cell(x0 + 50, 26, 44, 20, "b attn", "計算 H")}<path d="M {x0 + 94} 36 H {x0 + 126} V 59" class="arr" />
      <path d="M {x0 + 21} 78 V 98 H {x0 + 126} V 74" class="arr" />
      {@render plus(x0 + 126, 67)}
      {#if m}<text x={x0 + 106} y="30" class="m">100%</text><text x={x0 + 72} y="93" text-anchor="middle" class="m">100%</text>
      {:else}{@render cell(x0 + 50, 57, 44, 20, "b mlp", "gate 0.7")}<path d="M {x0 + 36} 67 H {x0 + 48}" class="arr" /><text x={x0 + 106} y="30" class="m">70%</text><text x={x0 + 72} y="93" text-anchor="middle" class="m">30%</text>{/if}
    {/each}
    <line x1="160" y1="18" x2="160" y2="112" stroke="var(--line)" />
  </Figure>
{:else if name === "laurel"}
  <Figure title="在捷徑上加一點可以學的東西" viewBox="0 0 320 126" caption="上面是主要的 attention 或 FFN（紫）。中間是原本的捷徑，直接通過。下面是新加的低秩路徑（橘）：先壓到很窄再放大，參數很少，負責簡單的修改">
    {@render cell(10, 52, 30, 22, "b emb", "x")}
    <path d="M 25 52 V 24 H 96" class="arr" />{@render cell(100, 12, 90, 24, "b attn", "attention / FFN")}<path d="M 190 24 H 262 V 55" class="arr" />
    <path d="M 42 63 H 254" class="arr" /><text x="146" y="58" text-anchor="middle" class="m">原本的捷徑</text>
    <path d="M 25 74 V 102 H 96" class="arr" /><path d="M 100 88 L 132 96 V 108 L 100 116 Z" class="b mlp" /><path d="M 158 96 L 190 88 V 116 L 158 108 Z" class="b mlp" /><path d="M 134 102 H 154" class="arr" /><path d="M 190 102 H 262 V 71" class="arr" />
    <Tex x={115} y={106} anchor="middle" tex="A" /><Tex x={175} y={106} anchor="middle" tex="B" />
    {@render plus(262, 63)}<path d="M 268 63 H 306" class="arr" />
  </Figure>
{:else if name === "cmp-residual-types"}
  <Figure title="後面的層怎麼拿到前面的結果" viewBox="0 0 320 196" tall caption="每一格的藍點是前面各層的輸出，紫色方塊是目前的層。線的粗細是比重：一般 residual 全部一樣；DenseFormer 用學好的固定比重；Hyper-Connections 先寫進幾條 stream 再讀；AttnRes 依內容決定">
    {#each [["一般 residual", [1.2, 1.2, 1.2, 1.2]], ["DenseFormer", [2.4, .5, .5, 2.8]], ["Hyper-Connections", null], ["Attention Residuals", [.4, 3.2, .4, 1.4]]] as [t, w], i}
      {@const x = (i % 2) * 160}{@const y = Math.floor(i / 2) * 98}
      <text x={x + 80} y={y + 12} text-anchor="middle">{t}</text>
      {#each range(4) as j}
        <circle cx={x + 24} cy={y + 28 + j * 17} r="5" class="b emb" />
        {#if w}<line x1={x + 29} y1={y + 28 + j * 17} x2={x + 104} y2={y + 53.5} stroke="var(--edge)" stroke-width={w[j]} />
        {:else}{#each range(2) as k}<line x1={x + 29} y1={y + 28 + j * 17} x2={x + 62} y2={y + 42 + k * 23} stroke="var(--edge)" stroke-width={(j + k) % 2 ? .5 : 1.7} />{/each}{/if}
      {/each}
      {#if !w}{#each range(2) as k}{@render cell(x + 62, y + 36 + k * 23, 20, 12, "b norm")}<line x1={x + 82} y1={y + 42 + k * 23} x2={x + 104} y2={y + 53.5} stroke="var(--edge)" stroke-width={k ? .6 : 2} />{/each}{/if}
      {@render cell(x + 104, y + 43, 42, 21, "b attn", "這一層")}
    {/each}
  </Figure>
{/if}
