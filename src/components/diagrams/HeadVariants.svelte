<!-- attention head 怎麼分配 K、V：MHA / GQA / MQA、GTA、GLA、MFA、TPA、MoH、DuoAttention、Hybrid heads、Differential attention -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  let { name } = $props();
  const C = ["var(--attn)", "var(--mlp)", "var(--emb)", "var(--rope)"];
  // 一個面板：n 個 Q head 連到 kv 個 KV head（q 依序平均分組）
  const panel = (x0, n, kv) => Array.from({ length: n }, (_, i) => ({ x: x0 + i * 22, g: Math.floor(i * kv / n) }));
  const kvx = (x0, n, kv, g) => x0 + ((g + 0.5) * n / kv) * 22 - 11;
  const P = [["MHA", 4, "每個 Q 一組 KV"], ["GQA", 2, "2 個 Q 共用"], ["MQA", 1, "全部共用"]];
  // Differential attention：同一個 query 對 10 個 token 的兩張分布
  const a1 = [.08, .1, .07, .09, .3, .08, .07, .09, .06, .06], a2 = [.09, .1, .08, .1, .06, .09, .08, .1, .1, .1];
  const lam = .8, d = a1.map((v, i) => Math.max(0, v - lam * a2[i]));
  // DuoAttention：16 個 token 的 KV cache
  const T = 16, keep = j => j < 2 || j >= T - 4;
  // MoH：6 個 head 的 router 分數
  const sc = [.31, .05, .22, .08, .27, .07], top = [0, 2, 4];
</script>

{#if name === "head-share"}
  <Figure title="Q head 和 KV head 怎麼對應" viewBox="0 0 320 118" caption="4 個 query head 對應的 K、V head 數：MHA 每個 head 各一組，GQA 每 2 個共用一組，MQA 全部共用一組。KV cache 的大小和下排的方塊數成正比">
    {#each P as [nm, kv, sub], p}
      {@const x0 = 14 + p * 104}
      <text x={x0 + 33} y="12" text-anchor="middle">{nm}</text>
      {#each panel(x0, 4, kv) as q, i}
        <rect x={q.x} y="22" width="16" height="16" rx="3" fill="var(--panel)" stroke={C[q.g]} />
        <text x={q.x + 8} y="34" text-anchor="middle" class="m">Q</text>
        <line x1={q.x + 8} y1="38" x2={kvx(x0, 4, kv, q.g) + 8} y2="70" stroke={C[q.g]} stroke-opacity=".7" />
      {/each}
      {#each Array(kv) as _, g}
        <rect x={kvx(x0, 4, kv, g) - 2} y="70" width="20" height="18" rx="3" fill="var(--panel)" stroke={C[g]} stroke-width="1.6" />
        <text x={kvx(x0, 4, kv, g) + 8} y="83" text-anchor="middle" class="m">KV</text>
      {/each}
      <text x={x0 + 33} y="106" text-anchor="middle" class="m">{sub}</text>
    {/each}
  </Figure>

{:else if name === "head-gta"}
  <Figure title="GQA 的一組 vs GTA 的一組" viewBox="0 0 320 134" caption="GQA 每組存 K、V 兩份；GTA 只存一份綁在一起的狀態 $S$，整份當 V、前半當 K 的內容部分，K 需要的位置資訊由一個所有 head 共用的小 RoPE 向量補上">
    <text x="70" y="12" text-anchor="middle">GQA：每組存 2 份</text>
    <text x="234" y="12" text-anchor="middle">GTA：每組存 1 份 + 共用 RoPE</text>
    {#each [0, 1] as i}<rect x={44 + i * 32} y="22" width="22" height="16" rx="3" class="b attn" /><text x={55 + i * 32} y="34" text-anchor="middle" class="m">Q</text>{/each}
    <rect x="30" y="70" width="36" height="20" rx="3" class="b attn" /><text x="48" y="84" text-anchor="middle">K</text>
    <rect x="76" y="70" width="36" height="20" rx="3" class="b mlp" /><text x="94" y="84" text-anchor="middle">V</text>
    <line x1="55" y1="38" x2="48" y2="70" class="ln" /><line x1="87" y1="38" x2="94" y2="70" class="ln" /><line x1="55" y1="38" x2="94" y2="70" class="ln dash" /><line x1="87" y1="38" x2="48" y2="70" class="ln dash" />
    <text x="70" y="114" text-anchor="middle" class="m">cache：K + V</text>
    {#each [0, 1] as i}<rect x={204 + i * 32} y="22" width="22" height="16" rx="3" class="b attn" /><text x={215 + i * 32} y="34" text-anchor="middle" class="m">Q</text>{/each}
    <rect x="196" y="70" width="60" height="20" rx="3" class="b norm" /><Tex x={226} y={84} anchor="middle" tex={"S"} />
    <rect x="266" y="70" width="22" height="20" rx="3" class="b rope" /><text x="277" y="84" text-anchor="middle" class="m">RoPE</text>
    <line x1="215" y1="38" x2="226" y2="70" class="ln" /><line x1="247" y1="38" x2="226" y2="70" class="ln" /><line x1="247" y1="38" x2="277" y2="70" class="ln dash" />
    <path d="M 196 94 h 30" stroke="var(--attn)" stroke-width="2" /><path d="M 196 98 h 60" stroke="var(--mlp)" stroke-width="2" />
    <text x="226" y="114" text-anchor="middle" class="m">前半→K，整份→V</text>
    <text x="242" y="128" text-anchor="middle" class="m">cache 約 GQA 的一半</text>
  </Figure>

{:else if name === "head-gla"}
  <Figure title="MLA vs Grouped Latent Attention（兩張 GPU）" viewBox="0 0 320 128" caption="MLA 的 4 個 head 共用一個 latent $c$，分到兩張 GPU 時兩邊都要存一份完整的 $c$；GLA 把 latent 拆成 $c_1$、$c_2$，每張 GPU 只存自己那組 head 用的那份">
    {#each [[10, "MLA"], [170, "GLA"]] as [x0, nm], p}
      <text x={x0 + 70} y="12" text-anchor="middle">{nm}</text>
      {#each [0, 1] as gpu}
        <rect x={x0 + gpu * 72} y="20" width="66" height="94" rx="6" fill="none" stroke="var(--line)" stroke-dasharray="3 3" />
        <text x={x0 + gpu * 72 + 33} y="110" text-anchor="middle" class="m">GPU {gpu}</text>
        {#each [0, 1] as h}<rect x={x0 + gpu * 72 + 8 + h * 28} y="28" width="22" height="16" rx="3" class="b attn" /><text x={x0 + gpu * 72 + 19 + h * 28} y="40" text-anchor="middle" class="m">h{gpu * 2 + h}</text>
          <line x1={x0 + gpu * 72 + 19 + h * 28} y1="44" x2={x0 + gpu * 72 + 33} y2="72" class="ln" />{/each}
        {#if p === 0}
          <rect x={x0 + gpu * 72 + 6} y="72" width="54" height="20" rx="3" class="b emb" /><Tex x={x0 + gpu * 72 + 33} y={86} anchor="middle" tex={"c"} />
        {:else}
          <rect x={x0 + gpu * 72 + 18} y="72" width="30" height="20" rx="3" class="b emb" /><Tex x={x0 + gpu * 72 + 33} y={86} anchor="middle" tex={gpu ? "c_2" : "c_1"} />
        {/if}
      {/each}
    {/each}
    <text x="80" y="124" text-anchor="middle" class="m">每張卡存完整 c（重複）</text>
    <text x="240" y="124" text-anchor="middle" class="m">每張卡只存自己的一份</text>
  </Figure>

{:else if name === "head-mfa"}
  <Figure title="Q 又多又寬，K、V 只有一個 head" viewBox="0 0 320 120" caption="MFA：Q 的投影拆成「壓窄 → 展開」兩個矩陣，換來 8 個更寬的 query head；它們都讀同一個 K、V head，KV cache 和 MQA 一樣小">
    <rect x="8" y="46" width="22" height="22" rx="3" class="b emb" /><Tex x={19} y={61} anchor="middle" tex={"x"} />
    <path d="M 30 57 h 10" class="arr" />
    <rect x="42" y="50" width="12" height="14" rx="2" class="b attn" /><text x="48" y="80" text-anchor="middle" class="m">壓窄</text>
    <path d="M 54 57 h 10" class="arr" />
    {#each Array(8) as _, i}
      <rect x={68 + i * 30} y="18" width="26" height="22" rx="3" class="b attn" /><text x={81 + i * 30} y="33" text-anchor="middle" class="m">Q{i}</text>
      <line x1={81 + i * 30} y1="40" x2="186" y2="80" stroke="var(--attn)" stroke-opacity=".45" />
    {/each}
    <path d="M 60 57 C 62 40 64 32 68 29" class="ln" />
    <rect x="162" y="80" width="48" height="20" rx="3" class="b mlp" stroke-width="1.6" /><text x="186" y="94" text-anchor="middle">K, V</text>
    <text x="186" y="114" text-anchor="middle" class="m">只有 1 個 head（cache 小）</text>
  </Figure>

{:else if name === "head-tpa"}
  <Figure title="一個 token 的 K：用外積的和來存" viewBox="0 0 320 112" caption={"一個 token 的 K 是「head 數 × head_dim」的表格（左）。TPA 把它寫成 $R$ 個「直的向量 × 橫的向量」相加，KV cache 只存這些小向量：$R\\,(n_h+d_{head})$ 個數字，而不是 $n_h\\cdot d_{head}$ 個"}>
    {#each Array(4) as _, r}{#each Array(8) as _, c}<rect x={8 + c * 9} y={24 + r * 9} width="8" height="8" fill="var(--attn)" fill-opacity={0.15 + 0.6 * ((r * 3 + c * 5) % 7) / 7} />{/each}{/each}
    <text x="44" y="14" text-anchor="middle" class="m">K：4 head × 8 維</text>
    <text x="90" y="46" text-anchor="middle">≈</text>
    {#each [0, 1] as k}
      {@const x0 = 104 + k * 112}
      {#if k}<text x={x0 - 8} y="46" text-anchor="middle">+</text>{/if}
      {#each Array(4) as _, r}<rect x={x0} y={24 + r * 9} width="8" height="8" fill={k ? "var(--mlp)" : "var(--emb)"} fill-opacity={0.3 + 0.15 * ((r + k * 2) % 4)} />{/each}
      <text x={x0 + 14} y="46" text-anchor="middle" class="m">⊗</text>
      {#each Array(8) as _, c}<rect x={x0 + 22 + c * 9} y="36" width="8" height="8" fill={k ? "var(--mlp)" : "var(--emb)"} fill-opacity={0.3 + 0.1 * ((c * 3 + k) % 6)} />{/each}
      <Tex x={x0 + 4} y={72} anchor="middle" muted tex={k ? "a_2" : "a_1"} /><Tex x={x0 + 58} y={58} anchor="middle" muted tex={k ? "b_2" : "b_1"} />
    {/each}
    <text x="44" y="78" text-anchor="middle" class="m">存 32 個數字</text>
    <text x="200" y="96" text-anchor="middle" class="m">R = 2：存 2 × (4 + 8) = 24 個數字（head 和維度越多越省）</text>
  </Figure>

{:else if name === "head-moh"}
  <Figure title="router 決定這個 token 用哪幾個 head" viewBox="0 0 320 120" caption="MoH：router 依目前的 token 替每個 head 打分數，只啟用分數最高的幾個（深色），輸出依分數加權相加；沒被選到的 head 這次不用算">
    <rect x="8" y="50" width="34" height="20" rx="3" class="b emb" /><text x="25" y="64" text-anchor="middle">token</text>
    <path d="M 42 60 h 14" class="arr" />
    <rect x="58" y="48" width="42" height="24" rx="4" class="b norm" /><text x="79" y="64" text-anchor="middle">router</text>
    {#each sc as s, i}
      {@const on = top.includes(i)}
      <line x1="100" y1="60" x2="130" y2={14 + i * 17} class="ln" stroke-opacity={on ? 1 : .3} />
      <rect x="132" y={6 + i * 17} width="44" height="14" rx="3" class={on ? "b attn" : "b off"} />
      <text x="154" y={17 + i * 17} text-anchor="middle" class="m">head {i}</text>
      <rect x="182" y={8 + i * 17} width={s * 120} height="10" fill={on ? "var(--attn)" : "var(--line)"} />
      <text x={186 + s * 120} y={17 + i * 17} class="m">{s.toFixed(2)}</text>
      {#if on}<line x1="252" y1={13 + i * 17} x2="276" y2="60" class="ln" />{/if}
    {/each}
    <rect x="276" y="50" width="38" height="20" rx="3" class="b attn" /><text x="295" y="64" text-anchor="middle">加權和</text>
    <text x="214" y="116" text-anchor="middle" class="m">分數（只留前 3 名）</text>
  </Figure>

{:else if name === "head-duo"}
  <Figure title="兩種 head，存的 KV cache 不同" viewBox="0 0 320 96" caption="retrieval head 需要翻遠處的內容，保留整段 KV cache；streaming head 只看開頭幾個（attention sink）和最近幾個 token，中間的丟掉，cache 大小固定">
    {#each [["retrieval head", false], ["streaming head", true]] as [nm, st], r}
      <text x="8" y={30 + r * 34} class="m">{nm}</text>
      {#each Array(T) as _, j}
        <rect x={84 + j * 14} y={18 + r * 34} width="12" height="18" rx="2" class={!st || keep(j) ? "b attn" : "b off"} stroke-dasharray={st && !keep(j) ? "2 2" : null} />
      {/each}
    {/each}
    <text x="98" y="88" text-anchor="middle" class="m">sink</text>
    <text x="280" y="88" text-anchor="middle" class="m">最近的 token</text>
    <text x="188" y="88" text-anchor="middle" class="m">中間不存</text>
  </Figure>

{:else if name === "head-hybrid"}
  <Figure title="同一層裡兩種 head 平行處理" viewBox="0 0 320 110" caption="Hymba：同一份輸入同時交給 attention head（精確查找）和 SSM head（固定大小的摘要），兩邊的輸出各自正規化後加權平均，再投影回去">
    <rect x="8" y="44" width="28" height="22" rx="3" class="b emb" /><Tex x={22} y={59} anchor="middle" tex={"x"} />
    <path d="M 36 55 C 50 55 50 26 64 26" class="arr" /><path d="M 36 55 C 50 55 50 84 64 84" class="arr" />
    <rect x="66" y="14" width="110" height="24" rx="4" class="b attn" /><text x="121" y="30" text-anchor="middle">attention heads</text>
    <rect x="66" y="72" width="110" height="24" rx="4" class="b norm" /><text x="121" y="88" text-anchor="middle">SSM heads</text>
    <path d="M 176 26 h 14" class="arr" /><path d="M 176 84 h 14" class="arr" />
    <rect x="192" y="16" width="38" height="20" rx="3" class="b" /><text x="211" y="30" text-anchor="middle" class="m">norm</text>
    <rect x="192" y="74" width="38" height="20" rx="3" class="b" /><text x="211" y="88" text-anchor="middle" class="m">norm</text>
    <path d="M 230 26 C 246 26 246 55 260 55" class="arr" /><path d="M 230 84 C 246 84 246 55 260 55" class="arr" />
    <rect x="262" y="44" width="50" height="22" rx="3" class="b" /><text x="287" y="59" text-anchor="middle">平均</text>
    <text x="121" y="54" text-anchor="middle" class="m">KV cache（多用 sliding window）</text>
    <text x="121" y="110" text-anchor="middle" class="m">固定大小的狀態</text>
  </Figure>

{:else if name === "head-diff"}
  <Figure title="兩張分布相減，雜訊互相抵消" viewBox="0 0 320 112" caption="同一個 query 對 10 個 token 的注意力。第一張有真正相關的 token（第 5 個），但其他 token 也分到不少；第二張主要是雜訊。相減後，大部分無關 token 的分數被抵消，相關的那個更突出">
    {#each [[a1, "softmax₁", "var(--attn)"], [a2, "softmax₂", "var(--edge)"], [d, "相減後", "var(--ok)"]] as [arr, nm, col], k}
      {@const x0 = 10 + k * 104}
      <text x={x0 + 45} y="12" text-anchor="middle" class="m">{nm}</text>
      <line x1={x0} y1="86" x2={x0 + 92} y2="86" class="ln" />
      {#each arr as v, i}<rect x={x0 + 2 + i * 9} y={86 - v * 200} width="7" height={v * 200} fill={col} fill-opacity={i === 4 ? 1 : .6} />{/each}
      {#if k < 2}<text x={x0 + 98} y="56" text-anchor="middle">{k ? "=" : "−λ"}</text>{/if}
    {/each}
    <text x="160" y="104" text-anchor="middle" class="m">第 5 個 token 是真正相關的</text>
  </Figure>
{/if}
