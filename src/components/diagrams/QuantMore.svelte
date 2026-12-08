<!-- 量化方法：GPTQ、AWQ、SmoothQuant、LLM.int8()、NF4、GGUF 基本量化、I-quant、imatrix、NVFP4、QAT -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  let { name } = $props();
  // 標準常態分布的密度
  const pdf = x => Math.exp(-x * x / 2);
  const NF4 = [-1, -.6962, -.5251, -.3949, -.2844, -.1848, -.0911, 0, .0796, .1609, .2461, .3379, .4407, .5626, .723, 1];
  const X = v => 160 + v * 130, curve = Array.from({ length: 81 }, (_, i) => { const v = -1 + i / 40; return `${i ? "L" : "M"} ${X(v)} ${70 - pdf(v * 2.6) * 50}`; }).join(" ");
  // activation 每個通道的大小（第 3 個是 outlier）
  const act = [.3, .25, 2.4, .35, .2, .28, 1.9, .3];
  const sm = act.map(a => Math.sqrt(a)), wmax = [.4, .45, .38, .42, .5, .4, .44, .41], ws = wmax.map((w, i) => w * Math.sqrt(act[i]));
</script>

{#if name === "gptq"}
  <Figure title="一欄一欄量化，誤差分給還沒量化的欄" viewBox="0 0 320 112" caption={"權重矩陣的欄依序處理：左邊已經量化好（固定不動），中間這欄正在量化，產生的誤差用 $H^{-1}$ 算出要怎麼分給右邊還沒量化的欄，讓整層的輸出誤差最小"}>
    {#each Array(10) as _, c}{#each Array(6) as _, r}
      <rect x={20 + c * 16} y={14 + r * 12} width="15" height="11" fill={c < 4 ? "var(--attn)" : c === 4 ? "var(--mlp)" : "var(--attn-bg)"} fill-opacity={c < 4 ? .6 : 1} stroke="var(--line)" stroke-width=".5" />
    {/each}{/each}
    <text x="52" y="100" text-anchor="middle" class="m">已量化</text><text x="92" y="100" text-anchor="middle" class="m">這一欄</text><text x="140" y="100" text-anchor="middle" class="m">待量化（會被調整）</text>
    <path d="M 92 10 C 92 -2 140 -2 140 10" class="arr" />
    <Tex x={200} y={40} tex={"\\text{誤差 }e=w-\\mathrm{quant}(w)"} />
    <Tex x={200} y={64} tex={"W_{\\text{右}}\\mathrel{-}= e\\cdot\\frac{H^{-1}_{:,q}}{H^{-1}_{qq}}"} />
  </Figure>

{:else if name === "awq"}
  <Figure title="輸入大的通道，權重先放大再量化" viewBox="0 0 320 116" caption="上排是每個輸入通道 activation 的平均大小，第 3、7 個特別大，對應的權重誤差會被放大。AWQ 把這幾個通道的權重乘上 $s$（輸入同時除以 $s$，結果不變），放大後的權重在 4-bit 刻度上的相對誤差變小">
    <text x="8" y="14" class="m">activation 大小</text>
    {#each act as a, i}<rect x={100 + i * 26} y={40 - a * 12} width="18" height={a * 12} fill={a > 1 ? "var(--mlp)" : "var(--emb)"} fill-opacity=".7" />{/each}
    <line x1="96" y1="40" x2="310" y2="40" class="ln" />
    <text x="8" y="62" class="m">權重 × s</text>
    {#each act as a, i}<rect x={100 + i * 26} y="50" width="18" height="18" rx="2" class={a > 1 ? "b mlp" : "b"} /><text x={109 + i * 26} y="63" text-anchor="middle" class="m">{a > 1 ? "×s" : "×1"}</text>{/each}
    <text x="8" y="92" class="m">輸入 ÷ s</text>
    {#each act as a, i}<rect x={100 + i * 26} y="80" width="18" height="18" rx="2" class={a > 1 ? "b mlp" : "b"} /><text x={109 + i * 26} y="93" text-anchor="middle" class="m">{a > 1 ? "÷s" : "÷1"}</text>{/each}
    <text x="200" y="112" text-anchor="middle" class="m">輸出不變，重要權重的量化誤差變小</text>
  </Figure>

{:else if name === "smoothquant"}
  <Figure title="把 activation 的 outlier 分一半給權重" viewBox="0 0 320 120" caption="左：activation（紫）有兩個通道特別大，INT8 很難同時表示大值和小值；權重（橘）很平均。SmoothQuant 把每個通道的 activation 除以 $s_j$、權重乘上 $s_j$（$\alpha=0.5$）。右：兩邊的最大值都變得溫和，都能用 INT8">
    {#each [[act, wmax, "原本"], [sm, ws, "平滑後"]] as [A, W, nm], k}
      <text x={20 + k * 160 + 64} y="12" text-anchor="middle" class="m">{nm}</text>
      <line x1={20 + k * 160} y1="62" x2={20 + k * 160 + 132} y2="62" class="ln" />
      {#each A as a, i}<rect x={22 + k * 160 + i * 16} y={62 - a * 18} width="6" height={a * 18} fill="var(--attn)" fill-opacity=".7" /><rect x={29 + k * 160 + i * 16} y={62 - W[i] * 18} width="6" height={W[i] * 18} fill="var(--mlp)" fill-opacity=".7" />{/each}
    {/each}
    <rect x="20" y="80" width="10" height="10" fill="var(--attn)" fill-opacity=".7" /><text x="34" y="89" class="m">activation 每個通道的最大值</text>
    <rect x="20" y="98" width="10" height="10" fill="var(--mlp)" fill-opacity=".7" /><text x="34" y="107" class="m">權重對應那一列的最大值</text>
  </Figure>

{:else if name === "int8-outlier"}
  <Figure title="少數 outlier 通道另外用 FP16 算" viewBox="0 0 320 112" caption="activation 矩陣 $X$ 的第 3、7 個通道有很大的值（深色）。LLM.int8() 把這兩個通道和權重對應的列拿出來用 FP16 相乘，其餘 99.9% 用 INT8 相乘，兩個結果相加">
    {#each Array(6) as _, r}{#each act as a, c}<rect x={14 + c * 12} y={14 + r * 12} width="11" height="11" fill={a > 1 ? "var(--mlp)" : "var(--attn)"} fill-opacity={a > 1 ? .9 : .25} />{/each}{/each}
    <Tex x={62} y={100} anchor="middle" muted tex={"X"} />
    <path d="M 116 40 C 140 40 140 26 160 26" class="arr" /><path d="M 116 60 C 140 60 140 76 160 76" class="arr" />
    <rect x="162" y="14" width="90" height="24" rx="3" class="b mlp" /><text x="207" y="30" text-anchor="middle" class="m">2 個通道：FP16</text>
    <rect x="162" y="64" width="90" height="24" rx="3" class="b attn" /><text x="207" y="80" text-anchor="middle" class="m">其餘：INT8</text>
    <path d="M 252 26 C 270 26 270 51 284 51" class="arr" /><path d="M 252 76 C 270 76 270 51 284 51" class="arr" />
    <circle cx="294" cy="51" r="9" class="b" /><text x="294" y="55" text-anchor="middle">+</text>
  </Figure>

{:else if name === "nf4"}
  <Figure title="NF4 的刻度跟著常態分布排" viewBox="0 0 320 112" caption="灰色曲線是權重的分布：大多集中在 0 附近。INT4 的 16 個刻度平均分布（下排），0 附近只分到幾個；NF4 依常態分布的分位數安排（上排），0 附近排得密、兩端排得疏，每個刻度被用到的機會差不多">
    <path d={curve + ` L ${X(1)} 70 L ${X(-1)} 70 Z`} fill="var(--line)" fill-opacity=".5" stroke="var(--edge)" />
    <line x1={X(-1)} y1="70" x2={X(1)} y2="70" class="ln" />
    {#each NF4 as v}<line x1={X(v)} y1="74" x2={X(v)} y2="84" stroke="var(--attn)" stroke-width="1.6" />{/each}
    {#each Array(16) as _, i}<line x1={X(-1 + i * 2 / 15)} y1="92" x2={X(-1 + i * 2 / 15)} y2="102" stroke="var(--mlp)" stroke-width="1.6" />{/each}
    <text x="10" y="84" class="m">NF4</text><text x="10" y="102" class="m">INT4</text>
  </Figure>

{:else if name === "gguf-legacy"}
  <Figure title="Q4_0 和 Q4_1 的一個 block" viewBox="0 0 320 104" caption="每 32 個權重一個 block。Q4_0 存一個 FP16 scale $d$ 和 32 個 4-bit 整數，還原時 $w=d\cdot q$；Q4_1 多存一個 FP16 的 min $m$，還原時 $w=d\cdot q+m$，可以處理不以 0 為中心的數值">
    {#each [["Q4_0", false, "4.5 bit / 權重"], ["Q4_1", true, "5.0 bit / 權重"]] as [nm, mn, b], r}
      <text x="8" y={28 + r * 40} class="m">{nm}</text>
      <rect x="46" y={16 + r * 40} width="28" height="18" rx="2" class="b norm" /><Tex x={60} y={29 + r * 40} anchor="middle" muted tex={"d"} />
      {#if mn}<rect x="76" y={16 + r * 40} width="28" height="18" rx="2" class="b rope" /><Tex x={90} y={29 + r * 40} anchor="middle" muted tex={"m"} />{/if}
      {#each Array(32) as _, i}<rect x={(mn ? 108 : 78) + i * 5.6} y={16 + r * 40} width="4.8" height="18" fill="var(--attn)" fill-opacity={.3 + .5 * ((i * 7) % 5) / 5} />{/each}
      <text x="312" y={46 + r * 40} text-anchor="end" class="m">{b}</text>
    {/each}
  </Figure>

{:else if name === "iquant"}
  <Figure title="8 個權重一起查表" viewBox="0 0 320 112" caption="IQ2 把 8 個權重的絕對值當成一組，從 codebook（事先挑好的幾百種常見組合）找最接近的一組，只存它的編號，再加上 8 個正負號。就像描述顏色時直接說色票編號">
    {#each [.4, .1, .7, .2, .5, .1, .3, .6] as v, i}<rect x={10 + i * 13} y={56 - v * 40} width="10" height={v * 40} fill="var(--attn)" fill-opacity=".6" />{/each}
    <text x="62" y="72" text-anchor="middle" class="m">8 個權重</text>
    <path d="M 118 40 h 20" class="arr" />
    <rect x="140" y="10" width="92" height="74" rx="4" class="b" /><text x="186" y="24" text-anchor="middle" class="m">codebook</text>
    {#each Array(4) as _, k}
      <text x="146" y={40 + k * 12} class="m mono">{["#126", "#127", "#128", "#129"][k]}</text>
      {#each Array(8) as _, i}<rect x={176 + i * 6} y={33 + k * 12} width="5" height="8" fill={k === 2 ? "var(--attn)" : "var(--edge)"} fill-opacity={k === 2 ? .7 : .25} />{/each}
    {/each}
    <path d="M 232 50 h 18" class="arr" />
    <text x="256" y="44" class="mono">#128</text><text x="256" y="60" class="m">+ 8 個正負號</text>
    <text x="186" y="104" text-anchor="middle" class="m">約 2 bit / 權重</text>
  </Figure>

{:else if name === "imatrix"}
  <Figure title="誤差要乘上輸入的大小" viewBox="0 0 320 110" caption="兩個權重量化誤差一樣大，但第 2 個對應的輸入平常大很多（imatrix 記錄的 $\sum x_j^2$），對輸出的影響也大很多。量化時優先把這些權重保留得準">
    <text x="8" y="14" class="m">平常的輸入大小 I</text>
    {#each [.3, 2.2, .5, .4, 1.6, .3] as v, i}<rect x={20 + i * 46} y={54 - v * 16} width="30" height={v * 16} fill={v > 1 ? "var(--mlp)" : "var(--emb)"} fill-opacity=".65" />{/each}
    <line x1="16" y1="54" x2="300" y2="54" class="ln" />
    <text x="8" y="72" class="m">量化誤差</text>
    {#each [.3, .3, .3, .3, .3, .3] as v, i}<rect x={20 + i * 46} y="78" width="30" height="8" fill="var(--edge)" fill-opacity=".5" />{/each}
    <text x="160" y="104" text-anchor="middle" class="m">對輸出的影響 ∝ I × 誤差²：橘色的權重要量化得更準</text>
  </Figure>

{:else if name === "nvfp4"}
  <Figure title="MXFP4 vs NVFP4" viewBox="0 0 320 104" caption="MXFP4 每 32 個 FP4 共用一個 E8M0 scale（只能是 2 的次方）。NVFP4 每 16 個共用一個 FP8 E4M3 scale（有小數，貼合得更準），再乘上整個 tensor 的 FP32 scale">
    {#each [["MXFP4", 32, "E8M0", "4.25 bit"], ["NVFP4", 16, "E4M3", "4.5 bit"]] as [nm, n, sc, b], r}
      <text x="8" y={28 + r * 40} class="m">{nm}</text>
      <rect x="54" y={16 + r * 40} width="34" height="18" rx="2" class="b norm" /><text x="71" y={29 + r * 40} text-anchor="middle" class="m">{sc}</text>
      {#each Array(n) as _, i}<rect x={92 + i * (n === 32 ? 5.6 : 11.2)} y={16 + r * 40} width={n === 32 ? 4.8 : 10.4} height="18" fill="var(--attn)" fill-opacity=".5" />{/each}
      <text x="312" y={46 + r * 40} text-anchor="end" class="m">{b} / 數字</text>
    {/each}
    <text x="92" y="98" class="m">（NVFP4 另有一個整個 tensor 的 FP32 scale）</text>
  </Figure>

{:else if name === "qat"}
  <Figure title="訓練時就先量化再算" viewBox="0 0 320 104" caption="前向傳播時，權重先量化再還原（fake quantization），模型看到的就是量化後的結果。四捨五入的梯度是 0，反向時用 straight-through estimator 直接把梯度傳回原本的高精度權重">
    <rect x="8" y="30" width="60" height="26" rx="4" class="b" /><text x="38" y="47" text-anchor="middle" class="m">BF16 權重</text>
    <path d="M 68 43 h 14" class="arr" />
    <rect x="84" y="30" width="78" height="26" rx="4" class="b mlp" /><text x="123" y="47" text-anchor="middle" class="m">量化 → 還原</text>
    <path d="M 162 43 h 14" class="arr" />
    <rect x="178" y="30" width="56" height="26" rx="4" class="b attn" /><text x="206" y="47" text-anchor="middle" class="m">前向</text>
    <path d="M 234 43 h 14" class="arr" /><text x="252" y="47" class="m">loss</text>
    <path d="M 264 56 C 264 92 38 92 38 56" class="arr" stroke-dasharray="4 3" /><text x="150" y="98" text-anchor="middle" class="m">反向：梯度直接跳過量化（STE）</text>
  </Figure>
{/if}
