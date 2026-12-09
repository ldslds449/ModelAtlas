<!-- Code Readout（vllm-sr/d3）：選項放在代碼下面，最後一個 token 接 255 列的 readout；full attention 層改成雙向 -->
<script>
  import Figure from "./Figure.svelte";
  let { name } = $props();
  const opts = [["A", "退款", .08], ["B", "技術支援", .86], ["C", "業務洽詢", .06]];
  const N = 6;   // mask 圖的 token 數
</script>

{#if name === "cro-flow"}
  <Figure title="選項變成代碼，最後一個 token 一次讀出機率" viewBox="0 0 320 190"
    caption="prompt 先列出狀態和問題，每個選項掛一個答案代碼（A、B、C…，最多 255 個）。主幹讀完整段 prompt，只取最後一個位置的 hidden，乘上 readout 矩陣（每個代碼一列）得到 255 個分數；這題沒用到的代碼遮成 −∞，剩下的做 softmax，就是每個選項的機率。不生成任何文字">
    <rect x="4" y="6" width="150" height="112" rx="4" class="b" />
    <text x="12" y="22" class="m">狀態：「APP 一直閃退…」</text>
    <text x="12" y="38" class="m">問題：要轉給哪個部門？</text>
    {#each opts as [c, t], i}
      <text x="12" y={56 + i * 16} class="m mono">{c}</text>
      <text x="28" y={56 + i * 16} class="m">{t}</text>
    {/each}
    <text x="12" y="108" class="m">只回答代碼。</text>
    <rect x="118" y="98" width="30" height="14" rx="2" class="b emb" />
    <text x="133" y="108" text-anchor="middle" class="m">末</text>

    <path class="arr" d="M 154 105 H 172" />
    <rect x="174" y="92" width="58" height="26" rx="4" class="b emb" />
    <text x="203" y="104" text-anchor="middle" class="m">hidden</text>
    <text x="203" y="114" text-anchor="middle" class="m">5120 維</text>

    <path class="arr" d="M 232 105 H 246" />
    <rect x="248" y="6" width="68" height="112" rx="4" class="b mlp" />
    <text x="282" y="20" text-anchor="middle" class="m">readout</text>
    <text x="282" y="30" text-anchor="middle" class="m">255 × 5120</text>
    {#each ["A", "B", "C", "D", "…", "IV"] as c, i}
      <text x="258" y={48 + i * 13} class="m mono">{c}</text>
      <rect x="276" y={40 + i * 13} width="34" height="9" rx="1" class={i < 3 ? "b off" : "b"} />
    {/each}

    <text x="4" y="140">softmax（只在 A、B、C 之間）</text>
    {#each opts as [c, t, p], i}
      <text x={8 + i * 104} y="160" class="m mono">{c}</text>
      <rect x={22 + i * 104} y="151" width="70" height="12" rx="2" class="b off" />
      <rect x={22 + i * 104} y="151" width={Math.max(70 * p, 1.5)} height="12" rx="2" class={p > .5 ? "mlp" : "attn"} />
      <text x={22 + i * 104} y="180" class="m">{p.toFixed(2)}</text>
    {/each}
  </Figure>

{:else if name === "cro-mask"}
  <Figure title="同一段 prompt，兩種層看到的範圍" viewBox="0 0 320 150"
    caption="一般語言模型的每一層都是 causal：第 3 個 token 看不到後面的選項。d3 只要讀懂 prompt，不用往後生成，所以 16 層 full attention 改成雙向，每個位置都能看到整段 prompt（左邊補的 padding 仍然遮掉）；48 層 Gated DeltaNet 是遞迴的，維持 causal。底色是能看到的位置">
    {#each [[10, "Gated DeltaNet 層：causal", false], [170, "Full attention 層：雙向", true]] as [x0, t, full]}
      <text x={x0} y="14" class="m">{t}</text>
      {#each Array(N) as _, r}
        {#each Array(N) as _, c}
          <rect x={x0 + 24 + c * 18} y={22 + r * 18} width="16" height="16" rx="2" class={full || c <= r ? "b attn" : "b off"} />
        {/each}
        <text x={x0 + 18} y={34 + r * 18} text-anchor="end" class="m">{r + 1}</text>
      {/each}
    {/each}
  </Figure>
{/if}
