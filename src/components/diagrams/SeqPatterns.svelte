<!-- 看得到哪些 token 的遮罩比較（full / sliding / chunked / 固定稀疏 / top-k 區塊 / NSA），以及 linear attention、RetNet、Mamba、RWKV 的機制圖 -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  let { name } = $props();
  // 遮罩格子：f(i, j) 回傳 0（看不到）或顏色
  const grid = (n, f) => { const out = []; for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) out.push({ i, j, c: j <= i ? f(i, j) : 0 }); return out; };
  const full = () => "var(--attn)";
  const slide = w => (i, j) => i - j < w ? "var(--attn)" : 0;
  const chunk = c => (i, j) => Math.floor(i / c) === Math.floor(j / c) ? "var(--attn)" : 0;
  const stat = (i, j) => i - j < 2 ? "var(--attn)" : j === 0 ? "var(--mlp)" : (i - j) % 3 === 0 ? "var(--emb)" : 0;
  // top-k 區塊：每 2 個 token 一塊，每個 query 區塊挑 1 個過去的區塊 + 目前區塊
  const pick = [-1, 0, 0, 1, 2, 0];
  const topk = b => (i, j) => { const qi = Math.floor(i / b), kj = Math.floor(j / b); return kj === qi || kj === pick[qi] ? "var(--attn)" : 0; };
  const CMP = [["Full", full], ["Sliding", slide(3)], ["Chunked", chunk(4)], ["固定稀疏", stat], ["Top-k 區塊", topk(2)]];
  // MoBA / NSA：12 個 token，每 3 個一塊
  const N = 12, B = 3, sel = [[0], [0], [1], [0, 2]];
  const moba = (i, j) => { const qb = Math.floor(i / B), kb = Math.floor(j / B); return kb === qb ? "var(--attn)" : sel[qb].includes(kb) && kb < qb ? "var(--mlp)" : 0; };
  const nsaC = (i, j) => Math.floor(j / B) < Math.floor(i / B) ? "var(--emb)" : 0;
  const nsaS = (i, j) => { const qb = Math.floor(i / B), kb = Math.floor(j / B); return sel[qb].includes(kb) && kb < qb ? "var(--mlp)" : 0; };
  const nsaW = slide(3);
  const gam = (g) => (i, j) => `color-mix(in srgb, var(--attn) ${Math.round(100 * g ** (i - j))}%, var(--bg))`;
  // Mamba：每個 token 的 Δ（大 = 記住、小 = 略過）
  const toks = ["今天", "嗯", "我", "在", "台北", "呃", "開會"], dl = [.9, .1, .7, .4, .95, .08, .8];
</script>

{#snippet mask(x0, y0, n, cell, f)}
  {#each grid(n, f) as g}<rect x={x0 + g.j * cell} y={y0 + g.i * cell} width={cell - 1} height={cell - 1} rx="1" fill={g.c || "var(--bg)"} stroke={g.c ? "none" : "var(--line)"} stroke-width=".5" />{/each}
{/snippet}

{#if name === "attn-compare"}
  <Figure title="每一列是一個 query，有顏色的格子是它看得到的 token" viewBox="0 0 320 96" caption="同樣 8 個 token：Full 看全部前文；Sliding 只看最近 3 個；Chunked 每 4 個一段，換段重來；固定稀疏是附近 + 第一個 token（橘）+ 每隔 3 個（藍）；Top-k 區塊依內容挑過去的一塊來看">
    {#each CMP as [nm, f], k}
      <text x={10 + k * 64 + 28} y="10" text-anchor="middle" class="m">{nm}</text>
      {@render mask(10 + k * 64, 16, 8, 7, f)}
    {/each}
    <text x="10" y="90" class="m">↓ query　→ key</text>
  </Figure>

{:else if name === "pat-chunked"}
  <Figure title="Sliding window vs Chunked" viewBox="0 0 320 120" caption="Sliding window 的視窗跟著每個 token 往後移，每個 token 都看得到前 3 個；Chunked 把序列切成每 4 個一段，段內才看得到，每段的第一個 token 只看得到自己">
    <text x="62" y="12" text-anchor="middle">Sliding（w = 4）</text>
    {@render mask(14, 20, 12, 8, slide(4))}
    <text x="230" y="12" text-anchor="middle">Chunked（C = 4）</text>
    {@render mask(182, 20, 12, 8, chunk(4))}
    {#each [4, 8] as c}<line x1={182 + c * 8 - .5} y1="20" x2={182 + c * 8 - .5} y2="116" stroke="var(--edge)" stroke-dasharray="2 2" />{/each}
  </Figure>

{:else if name === "pat-static"}
  <Figure title="固定的稀疏樣式" viewBox="0 0 320 120" caption="附近的 token（紫）+ 全域 token（橘，這裡是第一個 token，每個人都看得到它）+ 固定間隔（藍，每隔 3 個）。看哪裡事先就決定好，和內容無關">
    {@render mask(20, 14, 12, 8, stat)}
    {#each [["var(--attn)", "附近（sliding）"], ["var(--mlp)", "全域 token"], ["var(--emb)", "固定間隔"]] as [c, t], i}
      <rect x="140" y={30 + i * 24} width="12" height="12" rx="2" fill={c} /><text x="158" y={40 + i * 24}>{t}</text>
    {/each}
  </Figure>

{:else if name === "pat-moba"}
  <Figure title="每個 query 區塊挑最相關的過去區塊" viewBox="0 0 320 120" caption="12 個 token 每 3 個一塊。每個 query 用各區塊 key 的平均打分數，挑出最高的區塊（橘）來看，再加上自己所在的區塊（紫，只看前面的部分）">
    {@render mask(20, 14, N, 8, moba)}
    {#each [3, 6, 9] as c}<line x1={20 + c * 8 - .5} y1="14" x2={20 + c * 8 - .5} y2="110" stroke="var(--edge)" stroke-dasharray="2 2" /><line x1="20" y1={14 + c * 8 - .5} x2="116" y2={14 + c * 8 - .5} stroke="var(--edge)" stroke-dasharray="2 2" />{/each}
    <rect x="140" y="36" width="12" height="12" rx="2" fill="var(--mlp)" /><text x="158" y="46">router 挑出的區塊</text>
    <rect x="140" y="60" width="12" height="12" rx="2" fill="var(--attn)" /><text x="158" y="70">目前的區塊（一定看）</text>
    <Tex x={140} y={98} muted tex={"s_i=q\\cdot\\overline{K_{B_i}}"} />
  </Figure>

{:else if name === "pat-nsa"}
  <Figure title="NSA 的三條路線" viewBox="0 0 320 130" caption="壓縮：每 3 個 token 壓成一個摘要，粗略看完所有過去的區塊；選擇：依壓縮分支的分數挑出重要的區塊看原文；視窗：最近 3 個 token。三者的輸出由 gate 加權合併">
    {#each [["壓縮（摘要）", nsaC], ["選擇（原文）", nsaS], ["視窗（最近）", nsaW]] as [nm, f], k}
      <text x={14 + k * 104 + 48} y="12" text-anchor="middle" class="m">{nm}</text>
      {@render mask(14 + k * 104, 18, N, 8, f)}
    {/each}
    <text x="160" y="126" text-anchor="middle" class="m">輸出 = g₁·壓縮 + g₂·選擇 + g₃·視窗</text>
  </Figure>

{:else if name === "pat-retnet"}
  <Figure title="每個 head 的衰減速度不同" viewBox="0 0 320 112" caption={"RetNet 的平行形式：分數乘上 $\\gamma^{\\,i-j}$，越早的 token 顏色越淡。左邊 $\\gamma=0.5$ 的 head 只記得最近幾個，右邊 $\\gamma=0.9$ 的 head 記得比較久"}>
    {#each [[.5, "γ = 0.5（短記憶）"], [.9, "γ = 0.9（長記憶）"]] as [g, nm], k}
      <text x={40 + k * 160 + 40} y="12" text-anchor="middle" class="m">{nm}</text>
      {@render mask(40 + k * 160, 18, 10, 8.5, gam(g))}
    {/each}
  </Figure>

{:else if name === "linear-order"}
  <Figure title="換個順序乘，中間的矩陣就和長度無關" viewBox="0 0 320 118" caption="softmax 必須先算 $QK^\top$，得到 $T\times T$ 的分數表（長度變 2 倍，表變 4 倍）。拿掉 softmax 後可以先算 $K^\top V$，它只有 $d\times d$，不管序列多長都一樣大，這就是 linear attention 的狀態 $S$">
    <text x="80" y="12" text-anchor="middle">softmax：先算 QKᵀ</text>
    <rect x="14" y="22" width="16" height="60" class="b attn" /><Tex x={22} y={96} anchor="middle" muted tex={"Q"} />
    <rect x="36" y="22" width="60" height="16" class="b attn" /><Tex x={66} y={52} anchor="middle" muted tex={"K^\\top"} />
    <text x="104" y="54" text-anchor="middle">→</text>
    <rect x="114" y="22" width="60" height="60" class="b attn" /><Tex x={144} y={56} anchor="middle" tex={"T\\times T"} />
    <text x="250" y="12" text-anchor="middle">linear：先算 KᵀV</text>
    <rect x="200" y="22" width="60" height="16" class="b mlp" /><Tex x={230} y={52} anchor="middle" muted tex={"K^\\top"} />
    <rect x="266" y="22" width="16" height="60" class="b mlp" /><Tex x={274} y={96} anchor="middle" muted tex={"V"} />
    <text x="292" y="34" text-anchor="middle">→</text>
    <rect x="300" y="22" width="16" height="16" class="b norm" /><Tex x={308} y={52} anchor="middle" muted tex={"S"} />
    <text x="144" y="112" text-anchor="middle" class="m">隨 T² 成長</text>
    <text x="290" y="112" text-anchor="middle" class="m">固定 d × d</text>
  </Figure>

{:else if name === "mamba-select"}
  <Figure title="選擇性：每個 token 自己決定要不要寫進狀態" viewBox="0 0 320 104" caption="Mamba 從每個 token 算出步長 $\Delta$：$\Delta$ 大（「台北」）代表重要，狀態大幅更新去記住它；$\Delta$ 小（「嗯」「呃」）代表略過，狀態幾乎不變。固定係數的 S4 做不到這種依內容取捨">
    {#each toks as t, i}
      <rect x={14 + i * 43} y={70 - dl[i] * 50} width="30" height={dl[i] * 50} rx="2" fill={dl[i] > .5 ? "var(--attn)" : "var(--line)"} />
      <text x={29 + i * 43} y="86" text-anchor="middle">{t}</text>
    {/each}
    <line x1="10" y1="70" x2="310" y2="70" class="ln" />
    <Tex x={8} y={14} muted tex={"\\Delta_t"} />
    <text x="160" y="100" text-anchor="middle" class="m">深色：寫入狀態　淺色：略過</text>
  </Figure>

{:else if name === "rwkv-block"}
  <Figure title="RWKV 的一層" viewBox="0 0 320 112" caption="每一層有兩部分：time-mix 取代 attention，用逐步衰減的狀態混合前文；channel-mix 取代 FFN。兩者開頭都先做 token shift，把目前的 token 和前一個 token 按比例混合">
    <rect x="8" y="44" width="28" height="22" rx="3" class="b emb" /><Tex x={22} y={59} anchor="middle" tex={"x_t"} />
    <path d="M 36 55 h 12" class="arr" />
    <rect x="50" y="34" width="62" height="42" rx="4" class="b rope" /><text x="81" y="52" text-anchor="middle">token shift</text><Tex x={81} y={68} anchor="middle" muted tex={"x_t,\\ x_{t-1}"} />
    <path d="M 112 55 h 12" class="arr" />
    <rect x="126" y="34" width="72" height="42" rx="4" class="b attn" /><text x="162" y="52" text-anchor="middle">time-mix</text><text x="162" y="68" text-anchor="middle" class="m">衰減的狀態 S</text>
    <path d="M 198 55 h 12" class="arr" />
    <rect x="212" y="34" width="72" height="42" rx="4" class="b mlp" /><text x="248" y="52" text-anchor="middle">channel-mix</text><text x="248" y="68" text-anchor="middle" class="m">（像 FFN）</text>
    <path d="M 284 55 h 14" class="arr" />
    <path d="M 162 34 C 162 14 190 14 190 26 C 190 34 176 34 172 34" class="arr" /><text x="200" y="18" class="m">S 傳到下一步</text>
    <text x="160" y="100" text-anchor="middle" class="m">生成時只保留 S 和前一個 token，沒有 KV cache</text>
  </Figure>
{/if}
