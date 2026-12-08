<!-- Ark（Attention Routing Kernels）：router 決定每個 token 進 KV cache 還是壓進狀態；query 同時讀兩邊；和層級 hybrid 的比較 -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  let { name } = $props();
  // 12 個 token 和 router 分數；超過門檻的留在 KV cache
  const toks = ["小明", "的", "密碼", "是", "4729", "，", "他", "明天", "開會", "要", "用", "到"];
  const sc = [.72, .08, .34, .1, .93, .05, .18, .22, .3, .07, .12, .09];
  const tau = .5, W = 24, X0 = 16, base = 58, Hb = 38;
  const kept = sc.map(v => v > tau);
  // 圖 3：5 層 × 10 個 token，哪些格子存在 KV cache
  const NL = 5, NT = 10, P = 7;
  const arkKeep = [[4], [0, 4], [4, 8], [2], [0, 4, 6]];
  const panels = [
    { t: "Transformer", sub: "每層都存全部", mem: 234.9, cell: () => true, state: () => false },
    { t: "層級 hybrid（1:4）", sub: "1 層全存 + 4 層狀態", mem: 45.7, cell: l => l === 2, state: l => l !== 2 },
    { t: "Ark", sub: "每層存少數 + 狀態", mem: 25.3, cell: (l, j) => arkKeep[l].includes(j), state: () => true },
  ];
</script>

{#if name === "ark-route"}
  <Figure title="寫入：router 決定每個 token 放哪裡" viewBox="0 0 320 152"
    caption={"每個 token 寫入時，router 用 $\\sigma(W_R x)$ 打分。超過門檻 $\\tau$ 的（人名、數字）原封不動放進 KV cache，其他的寫進固定大小的狀態 $S$。論文的目標是只留約 10% 的 token"}>
    <text x={X0} y="10" class="m">router 分數</text>
    {#each toks as tk, j}
      {@const h = sc[j] * Hb}
      <rect x={X0 + j * W + 5} y={base - h} width={W - 10} height={h} rx="1.5" class={kept[j] ? "attn" : "emb"} />
      <rect x={X0 + j * W + 1} y={base + 4} width={W - 2} height="16" rx="3" class={kept[j] ? "attn" : "emb"} />
      <text x={X0 + j * W + W / 2} y={base + 16} text-anchor="middle" class="m" style="fill:var(--fg)">{tk}</text>
    {/each}
    <line x1={X0 - 4} y1={base - tau * Hb} x2={X0 + toks.length * W + 2} y2={base - tau * Hb} class="ln dash" />
    <Tex x={X0 + toks.length * W + 8} y={base - tau * Hb + 4} tex={"\\tau"} />
    <!-- 兩個去處 -->
    <path class="arr" d={`M ${X0 + 4 * W + W / 2} ${base + 22} L 92 106`} />
    <path class="arr" d={`M ${X0 + 8 * W} ${base + 22} L 228 106`} />
    <rect x="20" y="108" width="140" height="30" rx="5" class="attn" />
    <text x="30" y="121">KV cache：原文保留</text>
    <text x="30" y="133" class="m">小明、4729（2 / 12 個）</text>
    <rect x="172" y="108" width="132" height="30" rx="5" class="emb" />
    {#each Array(3) as _, i}{#each Array(3) as _, jj}<rect x={180 + jj * 6} y={112 + i * 7} width="5" height="6" fill="var(--emb)" fill-opacity={.25 + ((i * 3 + jj) % 4) * .15} />{/each}{/each}
    <text x="204" y="121">狀態 S：寫成摘要</text>
    <Tex x={204} y={133} muted tex={"S\\leftarrow S+\\phi(k)\\,v^\\top"} />
  </Figure>

{:else if name === "ark-read"}
  <Figure title="讀出：同時翻原文和摘要，共用一個分母" viewBox="0 0 320 132"
    caption={"問「密碼是多少？」時，query 對 KV cache 裡的每個 token 算 $e^{q^\\top k}$，對狀態算 $\\phi(q)^\\top z$。三者放在同一個分母裡變成加總為 1 的權重，和「4729」最像的 key 拿走大部分權重，答案就能精確找回"}>
    <rect x="8" y="50" width="48" height="26" rx="5" class="b" />
    <text x="32" y="62" text-anchor="middle" class="m" style="fill:var(--fg)">query</text>
    <text x="32" y="72" text-anchor="middle" class="m">密碼是？</text>
    <path class="arr" d="M 56 58 L 80 30" /><path class="arr" d="M 56 68 L 80 96" />
    <rect x="82" y="8" width="104" height="44" rx="5" class="attn" />
    <text x="90" y="21">KV cache</text>
    <Tex x={90} y={39} tex={"e^{q^\\top k_j}"} /><text x="122" y="39" class="m">每個 token</text>
    <rect x="82" y="78" width="104" height="44" rx="5" class="emb" />
    <text x="90" y="91">狀態 S</text>
    <Tex x={90} y={109} tex={"S^\\top\\phi(q),\\ \\phi(q)^\\top z"} />
    <path class="arr" d="M 186 30 L 204 52" /><path class="arr" d="M 186 100 L 204 78" />
    <!-- 正規化後的權重 -->
    <rect x="206" y="22" width="106" height="88" rx="5" class="b" />
    <text x="214" y="35" class="m">同一個分母正規化後</text>
    {#each [["4729", .8, "attn"], ["小明", .05, "attn"], ["摘要 S", .15, "emb"]] as [nm, w, c], i}
      <text x="214" y={56 + i * 20} class="m" style="fill:var(--fg)">{nm}</text>
      <rect x="250" y={48 + i * 20} width={w * 52} height="10" rx="2" class={c} />
      <text x={254 + w * 52} y={56 + i * 20} class="m">{w.toFixed(2)}</text>
    {/each}
  </Figure>

{:else if name === "ark-layout"}
  <Figure title="合起來：按 token 分，而不是按層分" viewBox="0 0 320 140"
    caption="5 層 × 10 個 token，有填色的格子是存在 KV cache 的 key / value，每層右邊的長方塊是固定大小的狀態。層級 hybrid 的 attention 層仍存全部 token，Ark 每層都只留少數。下方是論文 2B 模型的 KV cache + 狀態大小（元素數）">
    {#each panels as p, k}
      {@const x0 = 10 + k * 104}
      <text x={x0 + 44} y="11" text-anchor="middle">{p.t}</text>
      <text x={x0 + 44} y="23" text-anchor="middle" class="m">{p.sub}</text>
      {#each Array(NL) as _, l}
        {#each Array(NT) as _, j}
          <rect x={x0 + j * P} y={32 + l * P} width={P - 1} height={P - 1} class={p.cell(l, j) ? "attn" : "off"} stroke-width=".6" />
        {/each}
        {#if p.state(l)}<rect x={x0 + NT * P + 4} y={32 + l * P} width="12" height={P - 1} class="emb" stroke-width=".6" />{/if}
      {/each}
      <text x={x0} y="82" class="m">↑ 層　token →</text>
      <rect x={x0} y="92" width={Math.max(2, p.mem / 234.9 * 88)} height="10" rx="2" class="attn" />
      <text x={x0} y="116">{p.mem}M</text>
      {#if k > 0}<text x={x0} y="128" class="m">比 Transformer 少 {Math.round((1 - p.mem / 234.9) * 100)}%</text>{/if}
    {/each}
  </Figure>
{/if}
