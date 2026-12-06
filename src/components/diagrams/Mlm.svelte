<!-- MLM：遮住部分 token，讓模型用前後文猜 -->
<script>
  import Figure from "./Figure.svelte";
  const toks = ["今天", "天氣", "[MASK]", "好", "，", "[MASK]", "去", "公園"];
  const ans = { 2: "很", 5: "我們" };
</script>
<Figure viewBox="0 0 320 104" caption="遮住約 15% 的 token，讓模型同時看前文和後文猜回來（克漏字）">
  {#each toks as t, i}
    {@const x = 6 + i * 39}
    <rect x={x} y="56" width="35" height="22" rx="4" class={ans[i] ? "b rope" : "b"} /><text x={x + 17.5} y="71" text-anchor="middle" class={ans[i] ? "m" : ""} style:font-size={ans[i] ? "7px" : null}>{t}</text>
    {#if ans[i]}
      <path class="arr" d={`M ${x + 17.5} 56 V 36`} /><rect x={x} y="12" width="35" height="22" rx="4" class="b mlp" /><text x={x + 17.5} y="27" text-anchor="middle">{ans[i]}</text>
    {/if}
  {/each}
  <text x="160" y="96" text-anchor="middle" class="m">左右兩邊的字都能用來猜（雙向 attention）</text>
</Figure>
