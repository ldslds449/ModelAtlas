<!-- FFN 基礎：流程、參數比例、激活函數曲線、平行 block、key-value memory、memory layer、KAN；cmp-ffn-types 是比較表的總覽 -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  let { name } = $props();
  const range = n => Array.from({ length: n }, (_, i) => i);
  const erf = x => { const t = 1 / (1 + .3275911 * Math.abs(x)); const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - .284496736) * t + .254829592) * t * Math.exp(-x * x); return x < 0 ? -y : y; };
  const FN = { relu: x => Math.max(0, x), gelu: x => x * .5 * (1 + erf(x / Math.SQRT2)), silu: x => x / (1 + Math.exp(-x)), relu2: x => Math.max(0, x) ** 2 };
  // 曲線：把 [a, b] 畫到 x0..x0+w，y 每單位 u，0 在 y0
  const curve = (f, a, b, x0, w, y0, u) => range(61).map(i => { const x = a + (b - a) * i / 60; return `${i ? "L" : "M"}${(x0 + w * i / 60).toFixed(1)} ${(y0 - f(x) * u).toFixed(1)}`; }).join(" ");
  // key-value memory：5 個抽屜的符合程度
  const drawers = [["以「的」結尾", .05], ["談到國家", .7], ["首都是…", .95], ["程式碼", 0], ["數字", .02]];
</script>

{#snippet cell(x, y, w, h, cls, t = "")}
  <rect {x} {y} width={w} height={h} rx="3" class={cls} />
  {#if t !== ""}<text x={x + w / 2} y={y + h / 2 + 3.2} text-anchor="middle" class="m">{t}</text>{/if}
{/snippet}

{#if name === "ffn-flow"}
  <Figure title="放大、激活、縮回" viewBox="0 0 320 132" caption="一個 token 的 hidden（藍）先乘 $W_1$ 放大到 4 倍寬，激活函數把不符合的神經元關掉（虛線格），剩下的（橘）再乘 $W_2$ 縮回原本的寬度。每個 token 各做各的，不會互相影響">
    {#each range(4) as i}{@render cell(20, 42 + i * 12, 22, 10, "b emb")}{/each}
    {#each range(16) as i}{@render cell(116, 14 + i * 6.2, 22, 5, "b mlp")}{/each}
    {#each range(16) as i}{@render cell(188, 14 + i * 6.2, 22, 5, [1, 4, 5, 9, 12, 14].includes(i) ? "b mlp" : "b off dash")}{/each}
    {#each range(4) as i}{@render cell(284, 42 + i * 12, 22, 10, "b emb")}{/each}
    <path d="M 46 65 H 112" class="arr" /><path d="M 142 65 H 184" class="arr" /><path d="M 214 65 H 280" class="arr" />
    <Tex x={78} y={58} anchor="middle" tex="W_1" /><Tex x={248} y={58} anchor="middle" tex="W_2" /><text x="163" y="58" text-anchor="middle" class="m">激活</text>
    <text x="31" y="126" text-anchor="middle" class="m">d</text><text x="127" y="126" text-anchor="middle" class="m">4d</text><text x="199" y="126" text-anchor="middle" class="m">4d</text><text x="295" y="126" text-anchor="middle" class="m">d</text>
  </Figure>
{:else if name === "ffn-params"}
  <Figure title="一層的參數，FFN 佔三分之二" viewBox="0 0 320 78" caption="基本款的 FFN 放大 4 倍，兩個矩陣共 $8d^2$（橘）；MHA 的 Q、K、V、O 四個矩陣共 $4d^2$（紫）。改用 GQA 後 attention 的參數更少，FFN 的比例還會更高">
    {#each ["Q", "K", "V", "O"] as t, i}{@render cell(16 + i * 24, 22, 22, 30, "b attn", t)}{/each}
    {@render cell(114, 22, 94, 30, "b mlp")}{@render cell(210, 22, 94, 30, "b mlp")}
    <Tex x={161} y={41} anchor="middle" tex={String.raw`W_1`} /><Tex x={257} y={41} anchor="middle" tex={String.raw`W_2`} />
    <text x="63" y="14" text-anchor="middle" class="m">attention</text><text x="209" y="14" text-anchor="middle" class="m">FFN</text>
    <text x="63" y="68" text-anchor="middle" class="m">1/3</text><text x="209" y="68" text-anchor="middle" class="m">2/3</text>
  </Figure>
{:else if name === "act-curves"}
  <Figure title="ReLU 是折線，GELU 和 SiLU 是平滑的曲線" viewBox="0 0 320 124" caption="橫軸是輸入。ReLU（灰）在 0 的地方突然轉折，負的一側完全是 0。GELU（橘）和 SiLU（紫）慢慢轉彎，稍微負的輸入仍有一點負的輸出，所以還有梯度可以學">
    <line x1="20" y1="92" x2="300" y2="92" stroke="var(--line)" /><line x1="160" y1="8" x2="160" y2="110" stroke="var(--line)" />
    <path d={curve(FN.relu, -4, 3, 20, 245, 92, 28)} fill="none" stroke="var(--edge)" stroke-width="1.6" />
    <path d={curve(FN.gelu, -4, 3, 20, 245, 92, 28)} fill="none" stroke="var(--mlp)" stroke-width="1.8" />
    <path d={curve(FN.silu, -4, 3, 20, 245, 92, 28)} fill="none" stroke="var(--attn)" stroke-width="1.8" />
    {#each [["ReLU", "var(--edge)"], ["GELU", "var(--mlp)"], ["SiLU", "var(--attn)"]] as [t, c], i}<line x1="28" y1={20 + i * 14} x2="46" y2={20 + i * 14} stroke={c} stroke-width="2" /><text x="51" y={23 + i * 14} class="m">{t}</text>{/each}
    <text x="160" y="121" text-anchor="middle" class="m">0</text>
  </Figure>
{:else if name === "act-why"}
  <Figure title="沒有激活函數，兩層等於一層" viewBox="0 0 320 96" caption="上：兩個矩陣直接相乘，結果還是一個矩陣，多一層沒有用。下：中間加了激活函數（橘），就不能合併，每一層才能學到新的東西">
    {@render cell(20, 12, 44, 22, "b emb", "矩陣 1")}<path d="M 66 23 H 84" class="arr" />{@render cell(88, 12, 44, 22, "b emb", "矩陣 2")}<text x="152" y="27" text-anchor="middle">=</text>{@render cell(172, 12, 60, 22, "b emb", "一個矩陣")}
    {@render cell(20, 58, 44, 22, "b emb", "矩陣 1")}<path d="M 66 69 H 84" class="arr" />{@render cell(88, 58, 44, 22, "b mlp", "激活")}<path d="M 134 69 H 152" class="arr" />{@render cell(156, 58, 44, 22, "b emb", "矩陣 2")}<text x="220" y="73" text-anchor="middle">≠</text>{@render cell(240, 58, 60, 22, "b off dash", "一個矩陣")}
  </Figure>
{:else if name === "relu2"}
  <Figure title="平方讓弱的更弱、強的更強" viewBox="0 0 320 124" caption="ReLU（灰虛線）和 ReLU²（橘）。輸入小於 1 時平方後變小，大於 1 時變大；負的一側兩者都剛好是 0，所以仍然可以跳過計算">
    <line x1="20" y1="100" x2="300" y2="100" stroke="var(--line)" /><line x1="140" y1="8" x2="140" y2="106" stroke="var(--line)" />
    <path d={curve(FN.relu, -2, 2, 20, 240, 100, 23)} fill="none" stroke="var(--edge)" stroke-width="1.6" stroke-dasharray="4 3" />
    <path d={curve(FN.relu2, -2, 2, 20, 240, 100, 23)} fill="none" stroke="var(--mlp)" stroke-width="2" />
    <line x1="200" y1="77" x2="200" y2="100" stroke="var(--line)" stroke-dasharray="2 2" /><text x="200" y="113" text-anchor="middle" class="m">1</text><text x="140" y="118" text-anchor="middle" class="m">0</text>
    <text x="266" y="58" class="m">ReLU</text><text x="266" y="14" class="m">ReLU²</text><text x="76" y="92" text-anchor="middle" class="m">全部是 0</text>
  </Figure>
{:else if name === "parallel-block"}
  <Figure title="排隊做，或同時做" viewBox="0 0 320 150" caption="左：一般的做法，FFN（橘）要等 attention（紫）加回去才開始。右：兩者讀同一個 hidden、同時計算，最後一起加回 residual（中間的直線）">
    <text x="80" y="12" text-anchor="middle">依序</text><text x="240" y="12" text-anchor="middle">平行</text>
    <path d="M 40 20 V 144" class="arr" /><path d="M 40 32 H 92 V 40" class="arr" />{@render cell(64, 42, 56, 18, "b attn", "attention")}<path d="M 92 60 V 70 H 47" class="arr" />
    <path d="M 40 86 H 92 V 94" class="arr" />{@render cell(64, 96, 56, 18, "b mlp", "FFN")}<path d="M 92 114 V 126 H 47" class="arr" />
    {#each [70, 126] as y}<circle cx="40" cy={y} r="6" class="b" /><text x="40" y={y + 3.4} text-anchor="middle">+</text>{/each}
    <path d="M 240 20 V 144" class="arr" />
    <path d="M 240 38 H 200 V 58" class="arr" /><path d="M 240 38 H 280 V 58" class="arr" />{@render cell(172, 60, 56, 18, "b attn", "attention")}{@render cell(252, 60, 56, 18, "b mlp", "FFN")}
    <path d="M 200 78 V 104 H 233" class="arr" /><path d="M 280 78 V 104 H 247" class="arr" /><circle cx="240" cy="104" r="6" class="b" /><text x="240" y="107.4" text-anchor="middle">+</text>
  </Figure>
{:else if name === "ffn-memory"}
  <Figure title="一排貼了標籤的抽屜" viewBox="0 0 320 136" caption="輸入「法國的首都是」和每個 key（紫，標籤）比對，數字是符合的程度。符合的抽屜把 value（橘，內容）加進輸出，不符合的（虛線）幾乎沒有貢獻">
    {@render cell(6, 54, 74, 24, "b emb", "法國的首都是")}
    {#each drawers as [t, s], i}
      <path d="M 80 66 L 104 {20 + i * 24}" class="ln" stroke-opacity=".5" />
      {@render cell(106, 10 + i * 24, 66, 19, "b attn", t)}<text x="188" y={23 + i * 24} text-anchor="middle" class="m">{s}</text>
      {@render cell(204, 10 + i * 24, 44, 19, s > .5 ? "b mlp" : "b off dash", i === 2 ? "巴黎" : i === 1 ? "歐洲" : "")}
      {#if s > .5}<path d="M 250 {20 + i * 24} L 276 66" class="arr" />{/if}
    {/each}
    {@render cell(278, 54, 36, 24, "b emb", "輸出")}
  </Figure>
{:else if name === "memory-layer"}
  <Figure title="幾百萬格，只翻到最相關的幾格" viewBox="0 0 320 140" caption="query 切成兩半，各自和 8 個 key 比對（紫），兩邊的組合對應 8 × 8 = 64 個位置，不用逐一比對。只取出分數最高的幾格 value（橘），加權後加總。實際的表格有上百萬格">
    {@render cell(8, 38, 58, 18, "b emb", "query 前半")}{@render cell(8, 78, 58, 18, "b emb", "query 後半")}
    {#each range(8) as i}
      {@render cell(116, 26 + i * 12.5, 12, 10, [2, 5].includes(i) ? "b attn" : "b off")}{@render cell(134 + i * 12.5, 8, 10, 12, [1, 6].includes(i) ? "b attn" : "b off")}
      {#each range(8) as j}{@render cell(134 + j * 12.5, 26 + i * 12.5, 10, 10, [2, 5].includes(i) && [1, 6].includes(j) ? "b mlp" : "b off")}{/each}
    {/each}
    <path d="M 68 47 H 112" class="arr" /><path d="M 68 87 H 90 V 14 H 130" class="arr" />
    <path d="M 238 70 H 258" class="arr" />{@render cell(262, 58, 50, 24, "b mlp", "加權相加")}
    <text x="184" y="136" text-anchor="middle" class="m">64 格 value，只讀 4 格</text>
  </Figure>
{:else if name === "kan"}
  <Figure title="權重是一個數字，或一條曲線" viewBox="0 0 320 132" caption="左 MLP：每條連線一個數字，激活函數固定放在節點上（橘）。右 KAN：每條連線有自己學出來的曲線（紫），節點只負責相加">
    <text x="80" y="12" text-anchor="middle">MLP</text><text x="240" y="12" text-anchor="middle">KAN</text>
    {#each [0, 160] as x0, m}
      {#each range(3) as i}
        <line x1={x0 + 26} y1={34 + i * 36} x2={x0 + 122} y2="70" class="ln" /><circle cx={x0 + 20} cy={34 + i * 36} r="7" class="b emb" />
        {@const mx = x0 + 68}{@const my = 34 + i * 36 + (70 - 34 - i * 36) * .44}
        {#if m}<rect x={mx - 13} y={my - 9} width="26" height="18" rx="3" class="b attn" /><path d={[`M ${mx - 9} ${my + 5} q 5 -12 9 -5 t 9 -5`, `M ${mx - 9} ${my - 4} q 9 14 18 0`, `M ${mx - 9} ${my + 4} q 4 0 8 -4 t 10 -4`][i]} fill="none" stroke="var(--attn)" stroke-width="1.5" />
        {:else}{@render cell(mx - 13, my - 8, 26, 16, "b", ["0.8", "−1.2", "0.3"][i])}{/if}
      {/each}
      <circle cx={x0 + 132} cy="70" r="11" class={m ? "b" : "b mlp"} /><text x={x0 + 132} y="73.4" text-anchor="middle" class="m">{m ? "+" : "激活"}</text>
    {/each}
  </Figure>
{:else if name === "cmp-ffn-types"}
  <Figure title="同樣的位置，不同的做法" viewBox="0 0 320 178" tall caption="每一列是一種 FFN。橘色是這個 token 真的用到的參數，虛線是存著但沒用到的。Dense 的幾種每次全部用到；MoE 和 memory layer 只用一小部分，所以能放很多參數">
    {#each [["基本 FFN", 8, 8, "W₁ → 激活 → W₂"], ["ReLU²", 8, 8, "W₁ → 平方 → W₂"], ["SwiGLU", 8, 8, "gate ⊙ up → down"], ["MoE", 22, 3, "router 選幾個 expert"], ["Memory layer", 22, 1, "查表取 top-k"]] as [t, n, u, d], i}
      <text x="66" y={24 + i * 34} text-anchor="end" class="m">{t}</text>
      {#each range(n) as j}{@render cell(74 + j * 10.6, 12 + i * 34, 8.6, 16, (n === 8 ? j < u : i === 3 ? [4, 11, 17].includes(j) : j === 9) ? "b mlp" : "b off dash")}{/each}
      <text x={n === 8 ? 168 : 74} y={n === 8 ? 24 + i * 34 : 37.5 + i * 34} class="m">{d}</text>
    {/each}
  </Figure>
{/if}
