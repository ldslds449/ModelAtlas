<!-- Normalization 的用意：數字大小會改變 softmax 的行為；residual stream 越加越大，norm 讓每個 block 的輸入大小固定 -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  let { name } = $props();
  const softmax = z => { const e = z.map(v => Math.exp(v - Math.max(...z))); const s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); };
  const toks = ["貓", "狗", "車"];
  const sm = [
    { x0: 22, t: "分數 2、1、0", p: softmax([2, 1, 0]), note: "有輕重，三個都學得到" },
    { x0: 190, t: "放大 10 倍：20、10、0", p: softmax([20, 10, 0]), note: "幾乎全給一個，梯度≈0" },
  ];
  // 圖 2：residual stream 每層的大小（示意）和 norm 後的大小
  const grow = [1, 1.7, 2.6, 3.8, 5.3, 7.2];
  const cx = i => 44 + i * 42;
</script>

{#if name === "norm-softmax"}
  <Figure title="為什麼大小很重要：同樣的內容，放大後 softmax 就變了" viewBox="0 0 320 128"
    caption={"三個 token 的相對順序完全沒變，只是整體放大 10 倍，softmax 就把機率幾乎全給第一個，其他 token 的梯度也跟著消失。Normalization 把每層的輸入拉回固定大小，避免這種情況"}>
    {#each sm as s}
      <text x={s.x0 + 52} y="12" text-anchor="middle">{s.t}</text>
      <line x1={s.x0} y1="94" x2={s.x0 + 104} y2="94" class="ln" stroke-opacity=".5" />
      {#each s.p as v, i}
        <rect x={s.x0 + 8 + i * 34} y={94 - v * 64} width="22" height={Math.max(v * 64, .8)} rx="1.5" class="attn" />
        <text x={s.x0 + 19 + i * 34} y={90 - v * 64} text-anchor="middle" class="m">{v.toFixed(2)}</text>
        <text x={s.x0 + 19 + i * 34} y="106" text-anchor="middle" class="m" style="fill:var(--fg)">{toks[i]}</text>
      {/each}
      <text x={s.x0 + 52} y="122" text-anchor="middle" class="m">{s.note}</text>
    {/each}
    <path class="arr" d="M 136 60 H 178" />
    <Tex x={157} y={54} anchor="middle" tex={"\\times 10"} />
  </Figure>

{:else if name === "norm-stream"}
  <Figure title="residual stream 越加越大，norm 讓每一層的輸入回到同樣大小" viewBox="0 0 320 140"
    caption={"Pre-LN 的 residual stream 每層都會加上 attention 和 FFN 的輸出，越後面越大（示意）。每個 block 讀之前先做 norm，拿到的輸入都回到 RMS = 1；加回去的仍是原本的 stream，資訊不會被抹掉"}>
    <text x="8" y="12" class="m">residual stream 的大小</text>
    {#each grow as g, i}
      <rect x={cx(i) - 8} y={66 - g * 6.6} width="16" height={g * 6.6} rx="1.5" class="emb" />
      <text x={cx(i)} y={62 - g * 6.6} text-anchor="middle" class="m">{g.toFixed(1)}</text>
      <path class="arr" d={`M ${cx(i)} 70 V 86`} />
      <rect x={cx(i) - 8} y="104" width="16" height="12" rx="1.5" class="norm" />
      <text x={cx(i)} y="132" text-anchor="middle" class="m">第 {i + 1} 層</text>
    {/each}
    <Tex x={cx(5) + 14} y={82} muted tex={"\\div\\,\\mathrm{RMS}"} />
    <text x="8" y="98" class="m">norm 後：送進 attention / FFN 的輸入</text>
    <line x1="30" y1="104" x2="276" y2="104" class="ln dash" stroke-opacity=".6" />
    <Tex x={280} y={108} muted tex={"1"} />
  </Figure>
{/if}
