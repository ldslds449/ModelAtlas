<!-- Q4_K_M：同一個檔案裡不同權重用不同的量化型別（實際資料：Qwen3-0.6B-Q4_K_M.gguf） -->
<script>
  import Figure from "./Figure.svelte";
  // 每一列是一種權重，每一格是一層（28 層）；6 = Q6_K、4 = Q4_K
  const ROWS = [
    ["attn_q", "4444444444444444444444444444"], ["attn_k", "4444444444444444444444444444"],
    ["attn_v", "6664464464464464464464466666"], ["attn_output", "4444444444444444444444444444"],
    ["ffn_gate", "4444444444444444444444444444"], ["ffn_up", "4444444444444444444444444444"],
    ["ffn_down", "6664464464464464464464466666"],
  ];
  const X = 74, c = 8, Y0 = 18, rh = 13;
</script>
<Figure title="Q4_K_M 不是每個權重都用 4-bit" viewBox="0 0 320 150" caption="Qwen3-0.6B 的 Q4_K_M 檔：大部分 Linear 權重用 Q4_K（4.5 bit），對誤差比較敏感的 attn_v、ffn_down 在開頭、結尾和每隔幾層改用 Q6_K（6.56 bit）；embedding 用 Q6_K，norm 保留 F32">
  <text x={X} y="12" class="m">第 1 層</text><text x={X + 28 * c} y="12" text-anchor="end" class="m">第 28 層</text>
  {#each ROWS as [name, bits], r}
    {@const y = Y0 + r * rh}
    <text x={X - 6} y={y + 8.5} text-anchor="end" class="m mono">{name}</text>
    {#each bits as b, i}
      <rect x={X + i * c} {y} width={c - 1.5} height={rh - 3} rx="1.5" class={b === "6" ? "b attn" : "b mlp"} />
    {/each}
  {/each}
  <rect x={X} y="118" width="10" height="9" rx="1.5" class="b mlp" /><text x={X + 14} y="126" class="m">Q4_K · 4.5 bit</text>
  <rect x={X + 100} y="118" width="10" height="9" rx="1.5" class="b attn" /><text x={X + 114} y="126" class="m">Q6_K · 6.56 bit</text>
  <text x="160" y="144" text-anchor="middle" class="m">整個檔案平均約 4.9 bit / 權重（2 維以上的 tensor）</text>
</Figure>
