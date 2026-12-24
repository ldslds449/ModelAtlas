<!-- DASH 的區塊選擇、VHA 的 head 混合、SiTU 的曲線、殘差量化 -->
<script>
  import Figure from "./Figure.svelte";
  let { name } = $props();
  // DASH：7 個遠處區塊的 prior（1.5-entmax 之後多數剛好是 0），最後一塊是 local window
  const prior = [0, .55, 0, 0, .3, .15, 0];
  // SiTU：x 從 −6 到 14，和 SiLU 對照；β = 8
  const px = x => 40 + (x + 6) * 13, py = y => 96 - y * 6.4;
  const curve = f => Array.from({ length: 81 }, (_, i) => -6 + i / 4).map((x, i) => `${i ? "L" : "M"} ${px(x).toFixed(1)} ${py(f(x)).toFixed(1)}`).join(" ");
  const sig = x => 1 / (1 + Math.exp(-x));
  const silu = curve(x => Math.min(x * sig(x), 14)), situ = curve(x => 8 * Math.tanh(x / 8) * sig(x));
  // 殘差量化：每一級選到的 code 和剩下的誤差
  const rq = [{ code: 12, left: 60 }, { code: 401, left: 30 }, { code: 77, left: 14 }];
</script>

{#if name === "dash-select"}
  <Figure title="先看摘要，再決定讀哪些區塊" viewBox="0 0 320 128" caption="前文切成區塊（實際 32 個 token 一塊），每塊濃縮成一個摘要 key。query 對摘要打分數後做 entmax，不相關的區塊機率剛好是 0。選中的區塊連同機率一起送進 attention：log(機率) 加到分數上，所以挑選這一步也能從 loss 學到東西">
    <text x="8" y="24" class="m">前文</text>
    {#each Array(8) as _, b}<rect x={56 + b * 32} y="12" width="28" height="16" rx="3" class="b" class:attn={b === 7 || prior[b] > 0} />{/each}
    <text x="294" y="40" text-anchor="middle" class="m">最近的</text>
    <text x="8" y="62" class="m">摘要</text>
    {#each prior as _, b}<path d="M {70 + b * 32} 28 V 49" class="arr" /><circle cx={70 + b * 32} cy="57" r="5" class="b" />{/each}
    <text x="8" y="100" class="m">機率</text>
    {#each prior as p, b}
      <rect x={60 + b * 32} y={104 - p * 50} width="20" height={p * 50} fill="var(--attn)" />
      <text x={70 + b * 32} y="118" text-anchor="middle" class="m">{p || "0"}</text>
    {/each}
    <line x1="56" y1="104.5" x2="276" y2="104.5" stroke="var(--line)" />
    <text x="294" y="100" text-anchor="middle" class="m">一定讀</text>
  </Figure>
{:else if name === "vha-mix"}
  <Figure title="算完 attention 之後，讓 head 互相交換結果" viewBox="0 0 320 118" caption="左邊是 6 個 head 各自讀到的內容，因為共用同一組 K、V，彼此很像。中間先把所有 head 混成 2 份摘要（V），再分回每個 head（U），加到原本的輸出上。右邊每個 head 都拿到別的 head 的資訊">
    {#each Array(6) as _, i}
      <rect x="20" y={8 + i * 17} width="58" height="13" rx="3" class="b attn" /><text x="49" y={17.5 + i * 17} text-anchor="middle" class="m">head {i + 1}</text>
      <rect x="242" y={8 + i * 17} width="58" height="13" rx="3" class="b attn" /><text x="271" y={17.5 + i * 17} text-anchor="middle" class="m">head {i + 1}′</text>
      {#each [0, 1] as r}
        <line x1="78" y1={14.5 + i * 17} x2="148" y2={42 + r * 30} stroke="var(--edge)" stroke-opacity=".5" stroke-width=".7" />
        <line x1="172" y1={42 + r * 30} x2="242" y2={14.5 + i * 17} stroke="var(--edge)" stroke-opacity=".5" stroke-width=".7" />
      {/each}
    {/each}
    {#each [0, 1] as r}<rect x="148" y={33 + r * 30} width="24" height="18" rx="3" class="b mlp" />{/each}
    <text x="160" y="16" text-anchor="middle" class="m">rank 2 的摘要</text>
    <text x="160" y="114" text-anchor="middle" class="m">輸出 = 原本 + 混合</text>
  </Figure>
{:else if name === "situ-curve"}
  <Figure title="SiLU 會一直長大，SiTU 有上限" viewBox="0 0 320 124" caption="橫軸是 gate 的輸入。0 附近兩條線幾乎一樣；輸入變大之後 SiLU 跟著無限變大（灰線），SiTU 慢慢貼近上限 β（這裡畫 β = 8）">
    <line x1="40" y1={py(0)} x2="306" y2={py(0)} stroke="var(--line)" /><line x1={px(0)} y1="8" x2={px(0)} y2="108" stroke="var(--line)" />
    <line x1="40" y1={py(8)} x2="306" y2={py(8)} stroke="var(--mlp)" stroke-dasharray="3 3" /><text x="36" y={py(8) + 3} text-anchor="end" class="m">β</text>
    <path d={silu} fill="none" stroke="var(--edge)" stroke-width="1.6" /><path d={situ} fill="none" stroke="var(--mlp)" stroke-width="2" />
    <text x="262" y="16" text-anchor="end" class="m">SiLU</text><text x="300" y="62" text-anchor="end" class="m">SiTU</text>
    <text x={px(0)} y="119" text-anchor="middle" class="m">0</text>
  </Figure>
{:else if name === "rq-steps"}
  <Figure title="每一級補上一級剩下的誤差" viewBox="0 0 320 122" caption="第 1 級從 codebook 找最接近的向量，記下編號；剩下的誤差交給第 2 級，再剩的交給第 3 級。誤差越來越小，最後只要存幾個編號，就能拼回接近原本的向量">
    {#each rq as s, i}
      {@const x = 14 + i * 104}
      <text {x} y="16" class="m">第 {i + 1} 級</text>
      <rect {x} y="22" width="84" height="20" rx="3" class="b emb" /><text x={x + 42} y="35.5" text-anchor="middle">code {s.code}</text>
      <path d="M {x + 42} 42 V 60" class="arr" />
      <text {x} y="76" class="m">剩下的誤差</text>
      <rect {x} y="82" width="84" height="10" rx="2" fill="none" stroke="var(--line)" /><rect {x} y="82" width={84 * s.left / 100} height="10" rx="2" fill="var(--edge)" fill-opacity=".6" />
      {#if i < 2}<path d="M {x + 86} 87 C {x + 98} 87 {x + 92} 32 {x + 102} 32" class="arr" fill="none" />{/if}
    {/each}
    <text x="160" y="114" text-anchor="middle" class="m">這個位置存成 [12, 401, 77]</text>
  </Figure>
{/if}
