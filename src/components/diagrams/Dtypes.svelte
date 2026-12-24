<!-- 其他精度：FP64、TF32、FP8 變體、FP6、E8M0、MX、BFP、posit、低位元整數、三元、ggml 型別；cmp-* 是比較表的總覽 -->
<script>
  import Figure from "./Figure.svelte";
  let { name } = $props();
  const range = n => Array.from({ length: n }, (_, i) => i);
  const S = "var(--edge)", A = "var(--attn)", M = "var(--mlp)", E = "var(--emb)", T = "var(--norm)";
  // [名稱, 符號, 指數, 尾數]
  const VAR = [["E3M4", 1, 3, 4, 15.5], ["E4M3B11FNUZ", 1, 4, 3, 30], ["E4M3FNUZ", 1, 4, 3, 240], ["E4M3FN", 1, 4, 3, 448], ["E5M2", 1, 5, 2, 57344]];
  const lx = v => 178 + Math.log10(v) * 26;
  const vals = (e, m, bias) => { const o = new Set([0]); for (let i = 0; i < 2 ** e; i++) for (let j = 0; j < 2 ** m; j++) o.add(i ? 2 ** (i - bias) * (1 + j / 2 ** m) : 2 ** (1 - bias) * j / 2 ** m); return [...o]; };
  const F6 = [["E2M3", vals(2, 3, 1)], ["E3M2", vals(3, 2, 3)], ["FP4", vals(2, 1, 1)]];
  // ggml 型別的平均 bit（由官方的區塊大小算出）
  const BPW = [["F16",16,"f"],["BF16",16,"f"],["Q8_0",8.5,"q"],["F8_E4M3",8,"f"],["Q6_K",6.563,"k"],["Q5_1",6,"q"],["Q5_0",5.5,"q"],["Q5_K",5.5,"k"],["Q4_1",5,"q"],["Q4_0",4.5,"q"],["Q4_K",4.5,"k"],["IQ4_NL",4.5,"i"],["NVFP4",4.5,"m"],["IQ4_XS",4.25,"i"],["MXFP4",4.25,"m"],["Q3_K",3.438,"k"],["IQ3_S",3.438,"i"],["IQ3_XXS",3.063,"i"],["Q2_K",2.625,"k"],["IQ2_S",2.563,"i"],["IQ2_XS",2.313,"i"],["Q2_0",2.25,"t"],["IQ2_XXS",2.063,"i"],["TQ2_0",2.063,"t"],["IQ1_M",1.75,"i"],["PTQ1_0",1.75,"t"],["TQ1_0",1.688,"t"],["IQ1_S",1.563,"i"],["Q1_0",1.125,"t"]];
  const KC = { f: A, q: E, k: M, i: T, m: "var(--rope)", t: "var(--err)" };
  const PRE = [["Q8_0",7.96,0.0026],["Q6_K",6.14,0.0217],["Q5_K_M",5.33,0.0569],["Q5_K_S",5.21,0.1049],["Q5_1",5.65,0.1062],["Q5_0",5.21,0.1316],["Q4_K_M",4.58,0.1754],["Q4_K_S",4.37,0.2689],["Q4_1",4.78,0.4511],["Q4_0",4.34,0.4685],["Q3_K_L",4.03,0.5562],["Q3_K_M",3.74,0.6569],["Q3_K_S",3.41,1.6321],["Q2_K",2.96,3.5199]];
  const sx = g => 40 + (g - 2.7) * 50, sy = p => 122 - (Math.log10(p) + 2.8) * 31;
</script>

{#snippet bits(x, y, w, s, e, m, i = 0)}{#each range(s + e + m + i) as b}<rect x={x + b * w} {y} width={w - .8} height="12" rx="1" fill={i ? E : b < s ? S : b < s + e ? A : M} fill-opacity=".8" />{/each}{/snippet}
{#snippet cell(x, y, w, h, cls, t = "")}
  <rect {x} {y} width={w} height={h} rx="2" class={cls} />
  {#if t !== ""}<text x={x + w / 2} y={y + h / 2 + 3.2} text-anchor="middle" class="m">{t}</text>{/if}
{/snippet}

{#if name === "fp64-bits"}
  <Figure title="兩倍的長度，多出來的幾乎都給尾數" viewBox="0 0 320 78" caption="灰色是符號，紫色是指數，橘色是尾數。FP64 的尾數有 52 位，是 FP32 的兩倍多，所以有效數字從約 7 位變成 15–16 位">
    <text x="4" y="22" class="m">FP64</text>{@render bits(36, 12, 4.3, 1, 11, 52)}<text x="4" y="52" class="m">FP32</text>{@render bits(36, 42, 4.3, 1, 8, 23)}
    <text x="182" y="52" class="m">少一半的空間</text>
  </Figure>
{:else if name === "tf32-bits"}
  <Figure title="FP32 的範圍，FP16 的精度" viewBox="0 0 320 112" caption="灰色是符號，紫色是指數，橘色是尾數。TF32 的指數和 FP32 一樣長，尾數和 FP16 一樣長；虛線是計算時捨去的部分，在記憶體裡仍然佔 32 bit">
    {#each [["FP32", 8, 23], ["TF32", 8, 10], ["FP16", 5, 10]] as [t, e, m], i}
      <text x="4" y={20 + i * 34} class="m">{t}</text>{@render bits(38, 10 + i * 34, 8.6, 1, e, m)}
      {#if i === 1}{#each range(13) as b}<rect x={38 + (19 + b) * 8.6} y="44" width="7.8" height="12" rx="1" fill="none" stroke="var(--line)" stroke-dasharray="1.5 1.5" />{/each}{/if}
    {/each}
  </Figure>
{:else if name === "fp8-ranges"}
  <Figure title="都是 8 bit，最大值差幾千倍" viewBox="0 0 320 132" caption="左邊是位元配置（灰：符號，紫：指數，橘：尾數），右邊是能表示的最大值（對數刻度）。三種 E4M3 的位元配置一樣，只是偏移和特殊值的規則不同，最大值就從 30 變成 448">
    {#each VAR as [t, s, e, m, mx], i}{@const y = 10 + i * 24}
      <text x="4" y={y + 10} class="m">{t}</text>{@render bits(90, y, 9, s, e, m)}
      <rect x="178" {y} width={lx(mx) - 178} height="12" rx="2" fill={A} fill-opacity=".35" /><text x={lx(mx) > 280 ? lx(mx) - 4 : lx(mx) + 4} y={y + 9.5} text-anchor={lx(mx) > 280 ? "end" : "start"} class="m">{mx}</text>
    {/each}
  </Figure>
{:else if name === "fp6-values"}
  <Figure title="同樣 6 bit，選密一點還是遠一點" viewBox="0 0 320 124" caption="每條短線是一個能表示的正數。E2M3（橘）最大只到 7.5，但排得很密；E3M2（紫）可以到 28，越大越疏。下面的 FP4 對照，只有 0 到 6 的 8 個數字">
    {#each F6 as [t, v], r}{@const y = 14 + r * 34}
      <text x="4" y={y + 12} class="m">{t}</text><line x1="40" y1={y + 9} x2="312" y2={y + 9} stroke="var(--line)" />
      {#each v as x}<line x1={42 + x * 9.5} y1={y} x2={42 + x * 9.5} y2={y + 18} stroke={[M, A, E][r]} stroke-width="1.2" />{/each}
    {/each}
    {#each [0, 7.5, 14, 28] as x}<text x={42 + x * 9.5} y="116" text-anchor="middle" class="m">{x}</text>{/each}
  </Figure>
{:else if name === "e8m0-steps"}
  <Figure title="倍率只能是 2 的次方" viewBox="0 0 320 112" caption="這一組最大的數字是 21，理想的倍率是 3.5（剛好讓它落在 FP4 的上限 6）。E8M0 只有 2 和 4 可以選，只好用 4：最大的數字只用到 5.25，上面的空間浪費了">
    <line x1="24" y1="40" x2="306" y2="40" class="ln" />
    {#each [1, 2, 4, 8] as v}<line x1={24 + v * 33} y1="32" x2={24 + v * 33} y2="48" stroke={A} stroke-width="2" /><text x={24 + v * 33} y="62" text-anchor="middle" class="m">{v}</text>{/each}
    <circle cx={24 + 3.5 * 33} cy="40" r="4" fill={M} /><text x={24 + 3.5 * 33 - 4} y="26" text-anchor="middle" class="m">理想 3.5</text>
    <path d="M 143 34 Q 148 26 154 31" class="arr" /><text x="186" y="26" class="m">E8M0 選 4</text>
    <text x="24" y="84" class="m">0–6 用到的範圍</text><rect x="112" y="76" width="180" height="11" rx="2" class="b off" /><rect x="112" y="76" width={180 * 5.25 / 6} height="11" rx="2" class="b mlp" /><text x="112" y="102" class="m">0</text><text x={112 + 157} y="102" text-anchor="middle" class="m">5.25</text><text x="292" y="102" text-anchor="middle" class="m">6</text>
  </Figure>
{:else if name === "mx-family" || name === "cmp-block-formats"}
  <Figure title={name === "mx-family" ? "同樣的結構，換不同的元素" : "一組幾個，scale 多大"} viewBox="0 0 320 140" tall caption="每一列是一組：紫色是共用的 scale，橘色是元素，寬度照 bit 數畫。MX 格式都是 32 個元素配一個 8-bit scale；NVFP4 改成 16 個一組，這裡畫出 2 組">
    {#each [["MXFP8", 8, 1, "8.25"], ["MXFP6", 6, 1, "6.25"], ["MXFP4", 4, 1, "4.25"], ["NVFP4", 4, 2, "4.5"]] as [t, b, g, avg], r}{@const y = 20 + r * 30}{@const u = .78}
      <text x="4" y={y + 12} class="m">{t}</text>
      {#each range(g) as k}{@const x0 = 46 + k * (8 + 16 * b) * u}
        <rect x={x0} {y} width={8 * u - .5} height="16" fill={A} />{#each range(32 / g) as j}<rect x={x0 + (8 + j * b) * u} {y} width={b * u - .5} height="16" fill={M} fill-opacity=".55" />{/each}{/each}
      <text x="316" y={y + 12} text-anchor="end" class="m">{avg} bit</text>
    {/each}
    <text x="46" y="12" class="m">scale</text><text x="80" y="12" class="m">32 個元素</text><text x="316" y="12" text-anchor="end" class="m">平均</text>
  </Figure>
{:else if name === "bfp-share"}
  <Figure title="用最大的當單位，小的會失去細節" viewBox="0 0 320 122" caption="4 個數字共用一個指數，也就是同一個單位（這裡是 8，由最大的 100 決定）。每個只存「幾個單位」。大的數字誤差不大；3 不到半個單位，直接變成 0">
    <text x="4" y="27" class="m">原本</text><text x="4" y="67" class="m">存的整數</text><text x="4" y="107" class="m">還原</text>
    {#each [[100, 13], [42, 5], [17, 2], [3, 0]] as [v, q], i}{@const x = 62 + i * 50}
      {@render cell(x, 14, 40, 20, "b emb", v)}<path d="M {x + 20} 35 V 52" class="arr" />{@render cell(x, 54, 40, 20, "b mlp", q)}<path d="M {x + 20} 75 V 92" class="arr" />{@render cell(x, 94, 40, 20, q ? "b emb" : "b off dash", q * 8)}{/each}
    {@render cell(268, 54, 46, 20, "b attn", "× 8")}<text x="291" y="46" text-anchor="middle" class="m">共用</text>
  </Figure>
{:else if name === "posit-regime"}
  <Figure title="越接近 1，留給尾數的位元越多" viewBox="0 0 320 126" caption="三個 16-bit posit。灰：符號，青：長度會變的 regime，紫：指數，橘：尾數。接近 1 的數字 regime 很短，尾數有 11 位，比 FP16 多；非常大的數字 regime 很長，尾數就變少">
    {#each [["約 1", 2, 2, 11], ["約 100 萬", 6, 2, 7], ["約 10¹³", 12, 2, 1]] as [t, r, e, f], i}{@const y = 12 + i * 36}
      <text x="4" y={y + 10} class="m">{t}</text>{#each range(16) as b}<rect x={64 + b * 14} {y} width="13" height="14" rx="1.5" fill={b < 1 ? S : b < 1 + r ? T : b < 1 + r + e ? A : M} fill-opacity=".8" />{/each}
      <text x="292" y={y + 11} class="m">{f} 位</text>
    {/each}
    <text x="304" y="8" text-anchor="middle" class="m">尾數</text>
  </Figure>
{:else if name === "int-widths"}
  <Figure title="少 1 bit，等級就少一半" viewBox="0 0 320 128" caption="同一段範圍用不同位元數的整數來分格。INT4 有 16 格，INT3 有 8 格，INT2 只有 4 格。橘色的點是原本的數字，只能移到最近的格子，格子越少移得越遠">
    {#each [["INT4", 16], ["INT3", 8], ["INT2", 4], ["INT1", 2]] as [t, n], r}{@const y = 18 + r * 30}
      <text x="4" y={y + 3} class="m">{t}</text><line x1="44" y1={y} x2="300" y2={y} stroke="var(--line)" />
      {#each range(n) as i}<line x1={44 + 256 * i / (n - 1)} y1={y - 6} x2={44 + 256 * i / (n - 1)} y2={y + 6} stroke={E} stroke-width="1.6" />{/each}
      {@const p = 193}{@const q = 44 + 256 * Math.round((p - 44) / 256 * (n - 1)) / (n - 1)}
      <line x1={p} y1={y} x2={q} y2={y} stroke={M} stroke-width="2.5" /><circle cx={p} cy={y} r="3.4" fill={M} />
    {/each}
  </Figure>
{:else if name === "ternary-pack"}
  <Figure title="5 個三元權重剛好塞進 1 個 byte" viewBox="0 0 320 126" caption="5 個三選一共有 3⁵ = 243 種組合，比 1 個 byte 的 256 種少，所以可以編成一個號碼（TQ1_0、PTQ1_0）。下面是每個用 2 bit 的 TQ2_0：4 種組合只用到 3 種，浪費一些空間，但解開更快">
    {#each [1, 0, -1, -1, 1] as v, i}{@render cell(12 + i * 28, 14, 24, 22, v ? "b mlp" : "b off", v > 0 ? "+1" : v < 0 ? "−1" : "0")}{/each}
    <path d="M 154 25 H 182" class="arr" />{@render cell(186, 14, 64, 22, "b attn", "1 byte")}<text x="256" y="28" class="m">1.6 bit / 個</text>
    <line x1="10" y1="54" x2="310" y2="54" stroke="var(--line)" />
    {#each [1, 0, -1, -1] as v, i}{@render cell(12 + i * 28, 72, 24, 22, v ? "b mlp" : "b off", v > 0 ? "+1" : v < 0 ? "−1" : "0")}<text x={24 + i * 28} y="108" text-anchor="middle" class="m">{["10", "01", "00", "00"][i]}</text>{/each}
    <path d="M 126 83 H 182" class="arr" />{@render cell(186, 72, 64, 22, "b attn", "1 byte")}<text x="256" y="86" class="m">2 bit / 個</text>
  </Figure>
{:else if name === "ggml-lowbit"}
  <Figure title="只剩幾個檔位" viewBox="0 0 320 112" caption="$d$ 是一組共用的 scale。Q1_0 只能選 +d 或 −d，連 0 都沒有。Q2_0 有四檔：−d、0、+d、+2d。Q4_0 有 16 檔，作為對照">
    {#each [["Q1_0", [-1, 1], "128 個一組"], ["Q2_0", [-1, 0, 1, 2], "64 個一組"], ["Q4_0", range(16).map(i => i - 8), "32 個一組"]] as [t, v, g], r}{@const y = 20 + r * 32}
      <text x="4" y={y + 3} class="m">{t}</text><line x1="40" y1={y} x2="250" y2={y} stroke="var(--line)" />
      {#each v as q}<circle cx={150 + q * 13} cy={y} r="4" fill={[M, A, E][r]} />{#if r < 2}<text x={150 + q * 13} y={y + 15} text-anchor="middle" class="m" style:font-size="7.5px">{q}</text>{/if}{/each}
      <text x="316" y={y + 3} text-anchor="end" class="m">{g}</text>
    {/each}
  </Figure>
{:else if name === "ggml-block"}
  <Figure title="平均 bit 要把 scale 算進去" viewBox="0 0 320 126" caption="每一條是一個區塊，照 byte 數的比例畫：紫色是 scale 等額外資料，橘色是權重。Q4_0 每 32 個權重用 18 bytes，所以是 18 × 8 ÷ 32 = 4.5 bit，而不是 4 bit">
    {#each [["Q4_0", 2, 16, "18 bytes ÷ 32 = 4.5 bit"], ["MXFP4", 1, 16, "17 bytes ÷ 32 = 4.25 bit"], ["Q8_0", 2, 32, "34 bytes ÷ 32 = 8.5 bit"]] as [t, s, w, n], r}{@const y = 10 + r * 40}
      <text x="4" y={y + 12} class="m">{t}</text><rect x="44" {y} width={s * 7.8 - 1} height="16" fill={A} /><rect x={44 + s * 7.8} {y} width={w * 7.8 - 1} height="16" fill={M} fill-opacity=".55" />
      <text x="44" y={y + 28} class="m">{n}</text>
    {/each}
  </Figure>
{:else if name === "cmp-ggml-types"}
  <Figure title="每種型別平均用幾 bit" viewBox="0 0 320 384" tall caption="由大到小排列，數字包含 scale。顏色是類別：紫是浮點數、藍是基本量化、橘是 K-quant、青是 I-quant、粉紅是共用 scale 的 FP4、紅是三元和 1-bit 等極低位元。F32 是 32、F64 是 64，沒有畫出來">
    {#each BPW as [t, b, k], i}{@const y = 6 + i * 12.8}
      <text x="70" y={y + 8} text-anchor="end" class="m" style:font-size="8px">{t}</text><rect x="75" {y} width={b * 12.5} height="9.5" rx="1.5" fill={KC[k]} fill-opacity=".75" /><text x={79 + b * 12.5} y={y + 8} class="m" style:font-size="8px">{b}</text>
    {/each}
  </Figure>
{:else if name === "cmp-gguf-presets"}
  <Figure title="檔案越小，perplexity 增加越多" viewBox="0 0 320 156" tall caption="Llama 3 8B，數字來自 llama.cpp。橫軸是檔案大小（GB），縱軸是 perplexity 增加多少（對數刻度，越低越好）。同樣大小時，橘色的 K-quant 比藍色的舊格式低">
    <line x1="36" y1="132" x2="312" y2="132" class="ln" /><line x1="36" y1="8" x2="36" y2="132" class="ln" />
    {#each [3, 4, 5, 6, 7, 8] as g}<text x={sx(g)} y="144" text-anchor="middle" class="m">{g}</text>{/each}
    {#each [.01, .1, 1] as p}<line x1="36" y1={sy(p)} x2="312" y2={sy(p)} stroke="var(--line)" stroke-dasharray="2 3" /><text x="32" y={sy(p) + 3} text-anchor="end" class="m">{p}</text>{/each}
    {#each PRE as [t, g, p]}<circle cx={sx(g)} cy={sy(p)} r="3.4" fill={t.includes("_K") ? M : E} />{#if ["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q4_1", "Q5_1", "Q3_K_S", "Q2_K"].includes(t)}<text x={sx(g) + (t === "Q8_0" ? -6 : 6)} y={sy(p) + (t === "Q4_K_M" ? 11 : t === "Q5_K_M" ? 7 : 1)} text-anchor={t === "Q8_0" || t === "Q4_K_M" ? "end" : "start"} class="m">{t}</text>{/if}{/each}
  </Figure>
{/if}
