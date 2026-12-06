<script>
  import Figure from "./Figure.svelte";

  let { name } = $props();

  const examples = {
    "compressed-attn": {
      caption: "CSA 從壓縮區塊再挑候選，HCA 讀取更少、更粗的區塊。近期 KV 仍能直接讀取。",
      rows: [
        ["CSA", ["舊 token", "4:1 壓縮", "取前 k 個", "與近期 KV 合併"]],
        ["HCA", ["舊 token", "128:1 壓縮", "讀取可見區塊", "與近期 KV 合併"]],
      ],
    },
    "shared-kv": {
      caption: "第 4、6 層各自產生 Q。示意中的第 6 層直接沿用第 4 層的 K、V。",
      rows: [
        ["第 4 層", ["該層 hidden", "產生 Q、K、V", "保存 K、V", "attention"]],
        ["第 6 層", ["該層 hidden", "只產生 Q", "讀第 4 層 K、V", "attention"]],
      ],
    },
    "per-layer-embedding": {
      caption: "同一個 token 查出兩個逐層向量。每層的 gate 依自身 hidden 決定採用多少。",
      rows: [
        ["第 1 層", ["同一 token ID", "取第 1 段向量", "與該層 gate 相乘", "加回第 1 層"]],
        ["第 2 層", ["同一 token ID", "取第 2 段向量", "與該層 gate 相乘", "加回第 2 層"]],
      ],
    },
    mhc: {
      caption: "讀取路徑交給模組處理，舊 stream 則另外混合。兩路最後相加寫回各條 stream。",
      rows: [
        ["更新路徑", ["4 條舊 stream", "讀成 1 個向量", "attention 或 FFN", "分回 4 條 stream"]],
        ["保留路徑", ["4 條舊 stream", "列與欄正規化", "混合舊 stream", "加上更新結果"]],
      ],
    },
    mamba2: {
      caption: "每步都重用相同大小的狀態。新的 token 會影響這一步如何保留、寫入和讀出資訊。",
      rows: [
        ["第 1 步", ["初始狀態", "讀第 1 個 token", "更新狀態", "讀出第 1 步結果"]],
        ["第 2 步", ["沿用上一步狀態", "讀第 2 個 token", "更新同一份狀態", "讀出第 2 步結果"]],
      ],
    },
    "attention-sink": {
      caption: "加入 sink 後，部分機率移到 sink。加權和仍只讀取前文 token 的 V。",
      rows: [
        ["原本", ["兩個 token", "分數 0、0", "機率各 50%", "加權兩個 V"]],
        ["加入 sink", ["兩個 token + sink", "分數 0、0、0", "機率各約 33%", "只加權兩個 V"]],
      ],
    },
    "short-conv": {
      caption: "以長度 3 的因果 kernel 為例。視窗每次右移一格，輸出只使用當前與較早的位置。",
      rows: [
        ["第 3 步", ["讀第 1 個 token", "讀第 2 個 token", "讀第 3 個 token", "算第 3 步輸出"]],
        ["第 4 步", ["讀第 2 個 token", "讀第 3 個 token", "讀第 4 個 token", "算第 4 步輸出"]],
      ],
    },
    nope: {
      caption: "兩條路都做因果遮罩。NoPE 層直接用原本的 Q、K 算分數。",
      rows: [
        ["有 RoPE", ["Q、K", "依位置旋轉", "計算內積", "套用因果遮罩"]],
        ["NoPE", ["Q、K", "保留原向量", "計算內積", "套用因果遮罩"]],
      ],
    },
    mxfp4: {
      caption: "32 個權重共用一個 scale。用權重時，把 4-bit 值乘上同一個 scale。",
      rows: [
        ["寫入", ["32 個權重", "選 1 個 scale", "轉成 32 個 FP4", "以 136 bit 存放"]],
        ["讀取", ["讀取同一區塊", "拆出 1 個 scale", "還原 32 個 FP4", "逐一乘上 scale"]],
      ],
    },
  };

  const colors = ["emb", "norm", "attn", "mlp"];
  const example = $derived(examples[name]);
</script>

<Figure viewBox="0 0 416 116" caption={example.caption}>
  {#each example.rows as [label, steps], row (label)}
    {@const y = 19 + 55 * row}
    <text x="4" y={y - 5} class="m">{label}</text>
    {#each steps as step, i (step)}
      {@const x = 4 + i * 104}
      <rect class="b {colors[i]}" {x} {y} width="94" height="31" rx="5" />
      <text x={x + 47} y={y + 19} text-anchor="middle">{step}</text>
      {#if i < steps.length - 1}<path class="arr" d={`M${x + 95} ${y + 15.5}h8`} />{/if}
    {/each}
  {/each}
</Figure>
