<!-- 平行化：data parallel / FSDP、tensor parallel、pipeline parallel、expert parallel、context parallel -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  let { name } = $props();
  const G = ["var(--attn)", "var(--mlp)", "var(--emb)", "var(--rope)"];
  // pipeline 1F1B 示意：4 段、4 個 micro-batch，[段, 開始時間, F/B, micro-batch]
  const S = 4, M = 4, cells = Array(2 * (S + M) - 2);
  const fwd = [], bwd = [];
  for (let s = 0; s < S; s++) for (let m = 0; m < M; m++) { fwd.push([s, s + m, m]); bwd.push([s, S + M - 1 + (S - 1 - s) + m, m]); }
</script>

{#if name === "par-dp"}
  <Figure title="每張卡一份模型，各讀不同的資料" viewBox="0 0 320 118" caption="Data parallel：4 張 GPU 各有完整的模型，分別處理不同的 batch，反向傳播後用 all-reduce 把梯度平均，大家用同樣的梯度更新。FSDP / ZeRO-3 進一步讓每張卡只保管 1/4 的權重和 optimizer 狀態，用到時再臨時收齊">
    {#each Array(4) as _, i}
      {@const x = 12 + i * 76}
      <rect x={x} y="8" width="66" height="18" rx="3" class="b emb" /><text x={x + 33} y="21" text-anchor="middle" class="m">資料 {i + 1}</text>
      <path d="M {x + 33} 26 v 8" class="arr" />
      <rect x={x} y="36" width="66" height="30" rx="4" fill="var(--panel)" stroke={G[i]} /><text x={x + 33} y="50" text-anchor="middle" class="m">GPU {i}</text><text x={x + 33} y="61" text-anchor="middle" class="m">完整模型</text>
      <path d="M {x + 33} 66 v 10" class="ln" />
    {/each}
    <path d="M 45 76 H 273" class="ln" stroke-width="2" /><rect x="110" y="80" width="100" height="18" rx="9" class="b norm" /><text x="160" y="93" text-anchor="middle" class="m">all-reduce 平均梯度</text>
    <text x="160" y="114" text-anchor="middle" class="m">FSDP：每張卡只存 1/4，用到時 all-gather</text>
  </Figure>

{:else if name === "par-tp"}
  <Figure title="一個矩陣切成兩半，兩張卡各算一半" viewBox="0 0 320 120" caption="MLP 的第一個矩陣依輸出切（column parallel），第二個依輸入切（row parallel）。兩張卡各算出部分結果，最後一次 all-reduce 相加。中間不需要通訊，但每一層結束都要同步一次">
    <rect x="8" y="44" width="30" height="30" rx="3" class="b emb" /><Tex x={23} y={63} anchor="middle" tex={"X"} />
    {#each [0, 1] as g}
      <path d="M 38 59 C 50 59 50 {32 + g * 54} 62 {32 + g * 54}" class="arr" />
      <rect x="64" y={18 + g * 54} width="40" height="30" rx="3" fill="var(--panel)" stroke={G[g]} /><Tex x={84} y={37 + g * 54} anchor="middle" tex={g ? "A_2" : "A_1"} />
      <path d="M 104 {33 + g * 54} h 12" class="arr" />
      <rect x="118" y={18 + g * 54} width="40" height="30" rx="3" fill="var(--panel)" stroke={G[g]} /><text x="138" y={37 + g * 54} text-anchor="middle" class="m">GeLU</text>
      <path d="M 158 {33 + g * 54} h 12" class="arr" />
      <rect x="172" y={18 + g * 54} width="40" height="30" rx="3" fill="var(--panel)" stroke={G[g]} /><Tex x={192} y={37 + g * 54} anchor="middle" tex={g ? "B_2" : "B_1"} />
      <path d="M 212 {33 + g * 54} C 228 {33 + g * 54} 228 59 244 59" class="arr" />
      <text x="20" y={36 + g * 54} class="m">GPU {g}</text>
    {/each}
    <rect x="246" y="46" width="66" height="26" rx="13" class="b norm" /><text x="279" y="63" text-anchor="middle" class="m">all-reduce</text>
  </Figure>

{:else if name === "par-pp"}
  <Figure title="Pipeline：切成很多小份，讓每段同時忙" viewBox="0 0 320 112" caption="模型分成 4 段放在 4 張 GPU。資料切成 4 個 micro-batch（數字），前向（紫）一段接一段往下傳，反向（橘）再往回傳。灰色是閒置的 pipeline bubble；micro-batch 越多，bubble 的比例越小">
    {#each Array(S) as _, s}
      <text x="8" y={22 + s * 20} class="m">GPU {s}</text>
      {#each cells as _, t}<rect x={50 + t * 19} y={12 + s * 20} width="18" height="16" fill="var(--bg)" stroke="var(--line)" stroke-width=".5" />{/each}
      {#each fwd.filter(f => f[0] === s) as [, t, m]}<rect x={50 + t * 19} y={12 + s * 20} width="18" height="16" fill="var(--attn)" fill-opacity=".55" /><text x={59 + t * 19} y={24 + s * 20} text-anchor="middle" class="m">{m + 1}</text>{/each}
      {#each bwd.filter(f => f[0] === s) as [, t, m]}<rect x={50 + t * 19} y={12 + s * 20} width="18" height="16" fill="var(--mlp)" fill-opacity=".6" /><text x={59 + t * 19} y={24 + s * 20} text-anchor="middle" class="m">{m + 1}</text>{/each}
    {/each}
    <text x="50" y="104" class="m">時間 →</text>
  </Figure>

{:else if name === "par-ep"}
  <Figure title="token 被送到它選中的 expert 所在的卡" viewBox="0 0 320 120" caption="8 個 expert 分散在 4 張 GPU 上（每張 2 個）。router 替每個 token 選好 expert 之後，用 all-to-all 把 token 送到對應的卡，算完再送回原本的位置合併">
    {#each ["貓", "坐", "在", "墊"] as t, i}<rect x={10 + i * 30} y="8" width="24" height="18" rx="3" class="b emb" /><text x={22 + i * 30} y="21" text-anchor="middle">{t}</text>{/each}
    <text x="150" y="21" class="m">← 每個 token 選 2 個 expert</text>
    {#each [[0, 3], [0, 5], [1, 2], [1, 6], [2, 4], [2, 7], [3, 1], [3, 6]] as [t, e]}
      <line x1={22 + t * 30} y1="26" x2={30 + Math.floor(e / 2) * 76 + (e % 2) * 30 + 12} y2="70" stroke={G[t]} stroke-opacity=".6" />
    {/each}
    {#each Array(4) as _, g}
      <rect x={24 + g * 76} y="66" width="68" height="40" rx="5" fill="none" stroke="var(--line)" stroke-dasharray="3 3" />
      {#each [0, 1] as k}<rect x={30 + g * 76 + k * 30} y="70" width="24" height="20" rx="3" class="b mlp" /><text x={42 + g * 76 + k * 30} y="84" text-anchor="middle" class="m">E{g * 2 + k}</text>{/each}
      <text x={58 + g * 76} y="102" text-anchor="middle" class="m">GPU {g}</text>
    {/each}
    <text x="160" y="118" text-anchor="middle" class="m">dispatch（all-to-all）→ expert 計算 → combine（all-to-all）</text>
  </Figure>

{:else if name === "par-cp"}
  <Figure title="長序列切段，K、V 繞一圈" viewBox="0 0 320 120" caption="Context parallel：序列切成 4 段，每張 GPU 負責一段的 query。Ring attention 讓每張卡把自己那段的 K、V 傳給下一張，傳 3 輪後每張卡都看過所有 K、V，用 online softmax 累加出完整的結果">
    {#each Array(4) as _, i}<rect x={10 + i * 50} y="8" width="48" height="16" rx="2" fill={G[i]} fill-opacity=".35" /><text x={34 + i * 50} y="20" text-anchor="middle" class="m">第 {i + 1} 段</text>{/each}
    <text x="216" y="20" class="m">← 一條很長的序列</text>
    {#each Array(4) as _, i}
      {@const cx = 160 + Math.cos(Math.PI / 2 * i - Math.PI / 4) * 60}
      {@const cy = 74 + Math.sin(Math.PI / 2 * i - Math.PI / 4) * 30}
      <rect x={cx - 26} y={cy - 12} width="52" height="24" rx="4" fill="var(--panel)" stroke={G[i]} /><text x={cx} y={cy - 1} text-anchor="middle" class="m">GPU {i}</text><Tex x={cx} y={cy + 9} anchor="middle" muted tex={`Q_${i + 1}`} />
    {/each}
    <path d="M 228 86 C 236 104 190 112 172 108" class="arr" /><path d="M 148 108 C 120 112 86 104 92 88" class="arr" /><path d="M 92 60 C 86 44 120 36 146 40" class="arr" /><path d="M 174 40 C 200 36 236 44 228 62" class="arr" />
    <text x="160" y="78" text-anchor="middle" class="m">傳 K、V</text>
  </Figure>
{/if}
