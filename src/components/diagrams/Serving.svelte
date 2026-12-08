<!-- 推論與服務：prefill / decode、延遲指標、roofline、continuous batching、chunked prefill、PagedAttention、prefix caching、PD 分離、FlashAttention、取樣、KV offloading -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  let { name } = $props();
  // continuous batching：4 個位置、每個請求要產生的 token 數
  const reqs = [[0, 3], [0, 7], [0, 4], [0, 5], [3, 4], [4, 3], [5, 4], [7, 3], [8, 2]];
  const cols = ["var(--attn)", "var(--mlp)", "var(--emb)", "var(--rope)", "var(--norm)", "var(--sh)", "var(--attn-2)", "var(--mlp-2)", "var(--attn-3)"];
  // 取樣：5 個候選 token 的 logits
  const cand = ["的", "了", "是", "在", "嗎"], z = [2.2, 1.6, 1.1, .4, -.4];
  const soft = t => { const e = z.map(v => Math.exp(v / t)), s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); };
</script>

{#if name === "prefill-decode"}
  <Figure title="Prefill 一次處理整段 prompt，decode 一次一個 token" viewBox="0 0 320 124" caption="Prefill 把 prompt 的 8 個 token 一起算完，GPU 的運算單元幾乎全滿（compute-bound）。Decode 每一步只有 1 個新 token，卻要把全部權重和 KV cache 讀一遍，時間主要花在讀記憶體（memory-bound）">
    <text x="8" y="14" class="m">時間 →</text>
    <rect x="8" y="22" width="96" height="40" rx="4" class="b attn" />
    {#each Array(8) as _, i}<rect x={14 + i * 11} y="30" width="9" height="24" rx="1" fill="var(--attn)" fill-opacity=".5" />{/each}
    <text x="56" y="76" text-anchor="middle">prefill</text>
    {#each Array(6) as _, i}
      <rect x={112 + i * 33} y="22" width="28" height="40" rx="4" class="b mlp" />
      <rect x={122 + i * 33} y="30" width="9" height="24" rx="1" fill="var(--mlp)" fill-opacity=".6" />
    {/each}
    <text x="210" y="76" text-anchor="middle">decode：每步 1 個 token</text>
    <text x="8" y="98" class="m">運算單元</text><rect x="70" y="90" width="34" height="8" fill="var(--attn)" /><rect x="112" y="90" width="194" height="8" fill="var(--mlp)" fill-opacity=".25" />
    <text x="8" y="114" class="m">記憶體頻寬</text><rect x="70" y="106" width="34" height="8" fill="var(--attn)" fill-opacity=".3" /><rect x="112" y="106" width="194" height="8" fill="var(--mlp)" />
  </Figure>

{:else if name === "ttft"}
  <Figure title="使用者看到的兩種等待" viewBox="0 0 320 96" caption="TTFT：從送出到第一個 token 出現，主要是排隊加 prefill。TPOT：之後每個 token 之間的間隔，由 decode 決定。總時間約等於 TTFT 加上 TPOT 乘以輸出長度">
    <line x1="10" y1="50" x2="310" y2="50" class="ln" />
    <rect x="10" y="40" width="22" height="20" class="b off" /><text x="21" y="34" text-anchor="middle" class="m">排隊</text>
    <rect x="32" y="40" width="70" height="20" class="b attn" /><text x="67" y="54" text-anchor="middle" class="m">prefill</text>
    {#each Array(8) as _, i}<rect x={102 + i * 26} y="40" width="22" height="20" class="b mlp" /><text x={113 + i * 26} y="54" text-anchor="middle" class="m">t{i + 1}</text>{/each}
    <path d="M 10 72 h 92" class="ln" /><path d="M 10 68 v 8 M 102 68 v 8" class="ln" /><text x="56" y="88" text-anchor="middle">TTFT</text>
    <path d="M 128 72 h 26" class="ln" /><path d="M 128 68 v 8 M 154 68 v 8" class="ln" /><text x="141" y="88" text-anchor="middle">TPOT</text>
    <text x="250" y="30" text-anchor="middle" class="m">token 一個接一個出現</text>
  </Figure>

{:else if name === "roofline"}
  <Figure title="Roofline：速度上限由頻寬或算力決定" viewBox="0 0 320 132" caption="橫軸是每讀 1 byte 做幾次運算。左邊斜坡是 memory-bound：速度受記憶體頻寬限制。超過轉折點（H100 約 300 FLOPs / byte）才是 compute-bound。Decode（batch 小）落在最左邊，prefill 和大 batch 在右邊">
    <path class="arr" d="M 36 104 H 306" /><path class="arr" d="M 36 104 V 10" />
    <text x="306" y="128" text-anchor="end" class="m">arithmetic intensity（FLOPs / byte，對數）</text>
    <text x="32" y="18" text-anchor="end" class="m">速度</text>
    <path d="M 36 100 L 180 24 H 300" fill="none" stroke="var(--fg)" stroke-width="2" />
    <line x1="180" y1="24" x2="180" y2="104" class="ln dash" /><text x="180" y="116" text-anchor="middle" class="m">≈ 300</text>
    <text x="90" y="56" class="m" transform="rotate(-28 90 56)">memory-bound</text><text x="240" y="18" text-anchor="middle" class="m">compute-bound</text>
    <circle cx="52" cy="92" r="4" fill="var(--mlp)" /><text x="60" y="96" class="m">decode（batch 1）</text>
    <circle cx="130" cy="50" r="4" fill="var(--mlp)" fill-opacity=".6" /><text x="138" y="54" class="m">decode（batch 64）</text>
    <circle cx="262" cy="24" r="4" fill="var(--attn)" /><text x="262" y="40" text-anchor="middle" class="m">prefill</text>
  </Figure>

{:else if name === "continuous-batching"}
  <Figure title="靜態 batch vs continuous batching" viewBox="0 0 320 112" caption="4 個位置（列）隨時間（欄），顏色代表不同的請求。靜態 batch 要等整批最長的請求做完，先完成的位置空著（灰框）。Continuous batching 每一步都檢查，有人完成就立刻換下一個請求進來，GPU 一直滿載">
    <text x="8" y="12" class="m">靜態 batch</text><text x="168" y="12" class="m">continuous batching</text>
    {#each [[[0, 0, 3], [0, 7, 4]], [[1, 0, 7], [1, 7, 3]], [[2, 0, 4], [2, 7, 4]], [[3, 0, 5], [3, 7, 3]]] as row, r}
      {#each Array(11) as _, t}<rect x={8 + t * 13} y={18 + r * 14} width="12" height="12" rx="2" fill="var(--bg)" stroke="var(--line)" stroke-width=".6" /><rect x={168 + t * 13} y={18 + r * 14} width="12" height="12" rx="2" fill="var(--bg)" stroke="var(--line)" stroke-width=".6" />{/each}
      {#each row as [, s, n], k}{#each Array(n) as _, t}{#if s + t < 11}<rect x={8 + (s + t) * 13} y={18 + r * 14} width="12" height="12" rx="2" fill={cols[r + k * 4]} fill-opacity=".75" />{/if}{/each}{/each}
    {/each}
    {#each [[0, 0, 3, 0], [0, 3, 4, 4], [0, 7, 4, 8], [1, 0, 7, 1], [1, 7, 4, 5], [2, 0, 4, 2], [2, 4, 3, 6], [2, 7, 4, 7], [3, 0, 5, 3], [3, 5, 3, 4], [3, 8, 3, 0]] as [r, s, n, c]}
      {#each Array(n) as _, t}{#if s + t < 11}<rect x={168 + (s + t) * 13} y={18 + r * 14} width="12" height="12" rx="2" fill={cols[c]} fill-opacity=".75" />{/if}{/each}
    {/each}
    <text x="8" y="88" class="m">第二批要等第一批全部做完</text><text x="168" y="88" class="m">做完就換人，沒有空位</text>
    <text x="8" y="104" class="m">時間 →</text>
  </Figure>

{:else if name === "chunked-prefill"}
  <Figure title="長 prompt 切段，和 decode 一起排" viewBox="0 0 320 120" caption="不切段時，一個長 prompt 的 prefill 佔滿好幾步，正在 decode 的 3 個請求全部停住。切成固定大小的段之後，每一步都留位置給 decode（每個請求 1 個 token），大家都持續前進">
    {#each [["不切段", false], ["chunked prefill", true]] as [nm, ch], r}
      <text x="8" y={18 + r * 52} class="m">{nm}</text>
      {#each Array(5) as _, t}
        {@const x = 80 + t * 46}
        {#if !ch && t < 3}<rect x={x} y={8 + r * 52} width="40" height="34" rx="2" fill="var(--attn)" fill-opacity=".5" />
        {:else if ch}<rect x={x} y={8 + r * 52} width="40" height="22" rx="2" fill="var(--attn)" fill-opacity=".5" />{#each [0, 1, 2] as k}<rect x={x + k * 13.5} y={32 + r * 52} width="12" height="10" rx="2" fill="var(--mlp)" />{/each}
        {:else}{#each [0, 1, 2] as k}<rect x={x + k * 13.5} y={32 + r * 52} width="12" height="10" rx="2" fill="var(--mlp)" />{/each}{/if}
      {/each}
    {/each}
    <rect x="80" y="104" width="10" height="10" fill="var(--attn)" fill-opacity=".5" /><text x="94" y="113" class="m">prefill</text>
    <rect x="150" y="104" width="10" height="10" fill="var(--mlp)" /><text x="164" y="113" class="m">decode（每個請求 1 個 token）</text>
  </Figure>

{:else if name === "paged-attention"}
  <Figure title="邏輯上連續，實體上分散" viewBox="0 0 320 128" caption="每個請求的 KV cache 切成固定大小的 block，block table 記錄每一段放在哪個實體 block。兩個請求有相同的開頭時，可以指向同一個實體 block（block 3），不必存兩份">
    <text x="8" y="12" class="m">請求 A</text><text x="8" y="44" class="m">請求 B</text>
    {#each [[0, [3, 7, 1]], [1, [3, 5]]] as [r, tb]}
      {#each tb as b, i}<rect x={50 + i * 32} y={2 + r * 32} width="28" height="16" rx="2" class={i === 0 ? "b emb" : "b attn"} /><text x={64 + i * 32} y={14 + r * 32} text-anchor="middle" class="m">→{b}</text>{/each}
    {/each}
    <text x="80" y="64" text-anchor="middle" class="m">block table</text>
    <text x="230" y="12" text-anchor="middle" class="m">GPU 上的實體 block</text>
    {#each Array(8) as _, i}
      {@const used = [3, 7, 1, 5].includes(i)}
      <rect x={160 + (i % 4) * 36} y={22 + Math.floor(i / 4) * 30} width="32" height="24" rx="2" class={i === 3 ? "b emb" : used ? "b attn" : "b off"} />
      <text x={176 + (i % 4) * 36} y={38 + Math.floor(i / 4) * 30} text-anchor="middle" class="m">{i}</text>
    {/each}
    <text x="160" y="96" class="m">block 3：A、B 共用的開頭</text>
    <text x="160" y="110" class="m">灰色：空的，可以給新請求</text>
  </Figure>

{:else if name === "prefix-caching"}
  <Figure title="相同的開頭只算一次" viewBox="0 0 320 112" caption="三個請求都以同一段 system prompt 開頭，其中兩個還接著同一份文件。快取用前綴樹記錄算過的 KV cache：新請求沿著樹找到最長的相同開頭，直接重用，只 prefill 後面不同的部分（紫）">
    <rect x="8" y="44" width="80" height="22" rx="3" class="b emb" /><text x="48" y="59" text-anchor="middle" class="m">system prompt</text>
    <path d="M 88 55 C 100 55 100 28 112 28" class="arr" /><path d="M 88 55 C 100 55 100 84 112 84" class="arr" />
    <rect x="114" y="18" width="70" height="22" rx="3" class="b emb" /><text x="149" y="33" text-anchor="middle" class="m">同一份文件</text>
    <rect x="114" y="74" width="80" height="22" rx="3" class="b attn" /><text x="154" y="89" text-anchor="middle" class="m">請求 C 的問題</text>
    <path d="M 184 29 C 196 29 196 12 208 12" class="arr" /><path d="M 184 29 C 196 29 196 46 208 46" class="arr" />
    <rect x="210" y="2" width="80" height="20" rx="3" class="b attn" /><text x="250" y="16" text-anchor="middle" class="m">請求 A 的問題</text>
    <rect x="210" y="36" width="80" height="20" rx="3" class="b attn" /><text x="250" y="50" text-anchor="middle" class="m">請求 B 的問題</text>
    <rect x="210" y="76" width="10" height="10" fill="var(--emb-bg)" stroke="var(--emb)" /><text x="224" y="85" class="m">重用</text>
    <rect x="256" y="76" width="10" height="10" fill="var(--attn-bg)" stroke="var(--attn)" /><text x="270" y="85" class="m">要算</text>
  </Figure>

{:else if name === "pd-disagg"}
  <Figure title="Prefill 和 decode 分開部署" viewBox="0 0 320 104" caption="prompt 先到 prefill 節點（多張卡、追求算力），算好的 KV cache 透過高速網路傳給 decode 節點（追求頻寬、大 batch），由它持續產生 token。兩邊的卡數和平行方式可以分別調整">
    <text x="20" y="56" text-anchor="middle" class="m">prompt</text><path d="M 34 52 h 10" class="arr" />
    <rect x="46" y="20" width="96" height="62" rx="6" class="b attn" /><text x="94" y="36" text-anchor="middle">prefill 節點</text>
    {#each Array(4) as _, i}<rect x={54 + i * 21} y="48" width="17" height="22" rx="2" fill="var(--attn)" fill-opacity=".45" />{/each}
    <path d="M 142 51 h 40" class="arr" stroke-width="2" /><text x="162" y="44" text-anchor="middle" class="m">KV cache</text><text x="162" y="68" text-anchor="middle" class="m">RDMA</text>
    <rect x="184" y="20" width="96" height="62" rx="6" class="b mlp" /><text x="232" y="36" text-anchor="middle">decode 節點</text>
    {#each Array(4) as _, i}<rect x={192 + i * 21} y="48" width="17" height="22" rx="2" fill="var(--mlp)" fill-opacity=".45" />{/each}
    <path d="M 280 51 h 12" class="arr" /><text x="296" y="56" class="m">token</text>
    <text x="94" y="98" text-anchor="middle" class="m">compute-bound</text><text x="232" y="98" text-anchor="middle" class="m">memory-bound</text>
  </Figure>

{:else if name === "flash-attention"}
  <Figure title="分塊算，不把整張分數表寫出去" viewBox="0 0 320 124" caption="$QK^\top$ 是 $T\times T$ 的分數表。FlashAttention 每次只把一小塊 Q（列）和一小塊 K、V（欄）搬進晶片上的 SRAM，算完分數立刻乘上 V 累加到輸出，用 online softmax 修正前面的結果。整張表從頭到尾沒有寫回 GPU 記憶體（HBM）">
    <text x="60" y="12" text-anchor="middle" class="m">分數表 T × T（不存）</text>
    {#each Array(6) as _, i}{#each Array(6) as _, j}{#if j <= i}<rect x={12 + j * 16} y={18 + i * 16} width="15" height="15" fill={i === 3 && j === 1 ? "var(--attn)" : "var(--attn-bg)"} stroke="var(--line)" stroke-width=".5" />{/if}{/each}{/each}
    <text x="60" y="122" text-anchor="middle" class="m">一次算一塊（深色）</text>
    <rect x="140" y="26" width="76" height="70" rx="6" class="b norm" /><text x="178" y="42" text-anchor="middle">SRAM</text><text x="178" y="58" text-anchor="middle" class="m">很小、很快</text><text x="178" y="74" text-anchor="middle" class="m">一塊 Q、K、V</text>
    <rect x="236" y="26" width="76" height="70" rx="6" class="b" /><text x="274" y="42" text-anchor="middle">HBM</text><text x="274" y="58" text-anchor="middle" class="m">很大、較慢</text><text x="274" y="74" text-anchor="middle" class="m">Q、K、V、輸出</text>
    <path d="M 236 52 h -18" class="arr" /><path d="M 218 70 h 18" class="arr" />
    <path d="M 110 74 h 28" class="arr" />
  </Figure>

{:else if name === "sampling"}
  <Figure title="temperature 改變分布，top-p 剔除尾巴" viewBox="0 0 320 120" caption="同樣的 logits：temperature 0.5 讓機率集中在第一名，1.5 讓分布變平。top-p = 0.9 從機率最高的開始累加，到 90% 為止，剩下的（灰）不會被選到">
    {#each [[0.5, "τ = 0.5"], [1, "τ = 1"], [1.5, "τ = 1.5"]] as [t, nm], k}
      {@const p = soft(t)}
      {@const cum = p.map((_, i) => p.slice(0, i).reduce((a, b) => a + b, 0))}
      <text x={12 + k * 104 + 46} y="12" text-anchor="middle" class="m">{nm}</text>
      <line x1={12 + k * 104} y1="92" x2={12 + k * 104 + 92} y2="92" class="ln" />
      {#each p as v, i}
        <rect x={14 + k * 104 + i * 18} y={92 - v * 76} width="14" height={v * 76} fill={cum[i] < .9 ? "var(--attn)" : "var(--line)"} />
        <text x={21 + k * 104 + i * 18} y="106" text-anchor="middle" class="m">{cand[i]}</text>
      {/each}
    {/each}
    <text x="160" y="119" text-anchor="middle" class="m">灰色：被 top-p = 0.9 剔除</text>
  </Figure>

{:else if name === "kv-offload"}
  <Figure title="KV cache 分層存放" viewBox="0 0 320 112" caption="正在用的 KV cache 放在 GPU 記憶體；暫時用不到的搬到容量大很多的 CPU 記憶體或 SSD。下次遇到相同的開頭時讀回來，只要比重新 prefill 快就划算">
    {#each [["GPU HBM", "80–192 GB", "最快", "var(--attn)", 60], ["CPU 記憶體", "0.5–2 TB", "PCIe / NVLink-C2C", "var(--mlp)", 100], ["SSD / 分散式儲存", "數十 TB", "最慢、最大", "var(--emb)", 150]] as [nm, cap, bw, c, w], i}
      <rect x={160 - w} y={10 + i * 32} width={w * 2} height="26" rx="4" fill={c} fill-opacity=".18" stroke={c} />
      <text x="160" y={22 + i * 32} text-anchor="middle">{nm}</text><text x="160" y={33 + i * 32} text-anchor="middle" class="m">{cap}　{bw}</text>
    {/each}
    <path d="M 300 20 V 96" class="arr" /><text x="296" y="108" text-anchor="end" class="m">搬出去</text>
    <path d="M 20 96 V 20" class="arr" /><text x="24" y="108" class="m">讀回來</text>
  </Figure>
{/if}
