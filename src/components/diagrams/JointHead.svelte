<!-- Joint Schema Head（Cloudflare Clef）：生成答案 vs 一次替每個選項打分數；head 內部的資料流 -->
<script>
  import Figure from "./Figure.svelte";
  let { name } = $props();
  const gen = ["{", "status", ":", "over", "due", "}"];
  const qs = [
    { q: "status（單選）", opts: [["paid", .04], ["overdue", .91], ["draft", .05]] },
    { q: "large（是非）", opts: [["true", .97], ["false", .03]] },
  ];
</script>

{#if name === "jsh-vs-gen"}
  <Figure title="寫出答案，還是直接在選項上打分數" viewBox="0 0 320 178"
    caption="同一張發票問兩題。上：語言模型逐個 token 生成 JSON，每一步都要跑一次 decode，最後還要解析，寫錯格式或寫出選項以外的字就失敗。下：Joint Schema Head 讀完輸入後一次輸出每個選項的分數，每題各自 softmax，答案一定是合法選項，還附帶機率">
    <text x="4" y="12">生成答案</text>
    {#each gen as t, i}
      <rect x={8 + i * 44} y="20" width="40" height="20" rx="3" class="b emb" />
      <text x={28 + i * 44} y="34" text-anchor="middle" class="m mono">{t}</text>
      <text x={28 + i * 44} y="52" text-anchor="middle" class="m">第 {i + 1} 步</text>
    {/each}
    <path class="arr" d="M 272 30 H 284" />
    <text x="300" y="34" text-anchor="middle" class="m">解析</text>

    <text x="4" y="76">Joint Schema Head：一次 forward</text>
    {#each qs as g, gi}
      <text x={8 + gi * 160} y="94" class="m">{g.q}</text>
      {#each g.opts as [o, p], i}
        <text x={8 + gi * 160} y={112 + i * 20} class="m mono">{o}</text>
        <rect x={60 + gi * 160} y={103 + i * 20} width="70" height="12" rx="2" class="b off" />
        <rect x={60 + gi * 160} y={103 + i * 20} width={Math.max(70 * p, 1.5)} height="12" rx="2" class={p > .5 ? "mlp" : "attn"} />
        <text x={134 + gi * 160} y={112 + i * 20} class="m">{p.toFixed(2)}</text>
      {/each}
    {/each}
  </Figure>

{:else if name === "jsh-flow"}
  <Figure title="Head 裡面：選項找證據，問題彙整並互相參考" viewBox="0 0 320 206"
    caption="主幹讀完整段 prompt（輸入 + 問題 + 選項）後，head 取出三種向量。選項先對記憶做 cross-attention，到輸入裡找證據（Evidence Routing）；每題再把自己選項的證據加權彙整成「問題欄位」，經過幾層 decoder，題目之間互相看、也回頭讀輸入。最後比較問題欄位和每個選項，算出分數。虛線是 cross-attention 讀記憶">
    <rect x="90" y="6" width="140" height="24" rx="4" class="b emb" />
    <text x="160" y="22" text-anchor="middle">主幹最後一層 hidden</text>
    {#each [[52, "記憶：每個 token"], [160, "選項：hidden + 詞向量"], [268, "問題：hidden 取平均"]] as [cx, t]}
      <path class="arr" d="M 160 30 L {cx} 46" />
      <rect x={cx - 50} y="48" width="100" height="22" rx="4" class="b" />
      <text x={cx} y="63" text-anchor="middle" class="m">{t}</text>
    {/each}

    <rect x="110" y="94" width="100" height="26" rx="4" class="b attn" />
    <text x="160" y="111" text-anchor="middle">Evidence Routing</text>
    <path class="arr" d="M 160 70 V 92" />
    <path class="arr dash" d="M 60 70 L 108 102" />

    <rect x="218" y="94" width="100" height="26" rx="4" class="b mlp" />
    <text x="268" y="111" text-anchor="middle">問題欄位</text>
    <path class="arr" d="M 268 70 V 92" />
    <path class="arr" d="M 210 107 H 216" />

    <rect x="218" y="136" width="100" height="26" rx="4" class="b rope" />
    <text x="268" y="149" text-anchor="middle">Field Decoder</text>
    <text x="268" y="159" text-anchor="middle" class="m">題目之間互相看</text>
    <path class="arr" d="M 268 120 V 134" />
    <path class="arr dash" d="M 40 70 C 40 150, 150 150, 216 149" />

    <rect x="80" y="178" width="200" height="24" rx="4" class="b norm" />
    <text x="180" y="194" text-anchor="middle">每個選項的分數：cosine + MLP + 先驗</text>
    <path class="arr" d="M 160 120 V 176" />
    <path class="arr" d="M 268 162 L 250 176" />
  </Figure>
{/if}
