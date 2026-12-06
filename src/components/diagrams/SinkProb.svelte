<!-- attention sink：softmax 分母多一項可學習分數，沒事做的 head 可以把機率丟給它（它沒有 V） -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  const B = 84, H = 64;
  const es = Math.exp(2), ps = es / (es + 2), pt = 1 / (es + 2);
  const groups = [
    { title: "沒有 sink", x: 30, bars: [["t_1", 0.5], ["t_2", 0.5]], out: "o=0.5\\,v_1+0.5\\,v_2" },
    { title: "有 sink（分數 2）", x: 178, bars: [["sink", ps, true], ["t_1", pt], ["t_2", pt]], out: `o=${pt.toFixed(2)}\\,v_1+${pt.toFixed(2)}\\,v_2` },
  ];
</script>
<Figure title="機率分去哪裡" viewBox="0 0 320 132" caption="前文都和這個 head 無關時（兩個 token 分數都是 0）：沒有 sink 只能硬把機率平分給 token，輸出是它們 V 的平均；有 sink 時大部分機率分給 sink，而 sink 沒有 V，輸出就接近 0">
  {#each groups as g}
    <text x={g.x + g.bars.length * 19} y="10" text-anchor="middle" class="m">{g.title}</text>
    <line x1={g.x - 6} y1={B} x2={g.x + g.bars.length * 38} y2={B} class="ln" stroke-opacity=".5" />
    {#each g.bars as [lab, p, sink], i}
      {@const x = g.x + i * 38}
      <rect {x} y={B - p * H} width="26" height={p * H} rx="2" class={sink ? "b off dash" : "b attn"} stroke={sink ? "var(--edge)" : undefined} />
      <text x={x + 13} y={B - p * H - 4} text-anchor="middle" class="m">{p.toFixed(2)}</text>
      {#if sink}<text x={x + 13} y={B + 12} text-anchor="middle" class="m">sink</text>{:else}<Tex x={x + 13} y={B + 12} anchor="middle" muted tex={lab} />{/if}
    {/each}
    <Tex x={g.x + g.bars.length * 19} y={122} anchor="middle" tex={g.out} />
  {/each}
</Figure>
