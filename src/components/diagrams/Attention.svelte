<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  const w = [0.15, 0.2, 0.25, 0.4];
</script>
<Figure title="一個 token 怎麼看前文" viewBox="0 0 320 130" caption="第 4 個 token 的輸出 = 前 4 個 token 的 value 依 softmax 權重相加；第 5 個被 causal mask 擋掉">
  <rect class="b attn" x="128" y="8" width="64" height="24" rx="5" /><Tex x={160} y={24} anchor="middle" tex={"\\text{輸出 } o_4"} />
  {#each [0,1,2,3,4] as i}
    {@const x = 28 + i * 62}
    <rect class={i === 4 ? "b off" : i === 3 ? "b attn" : "b"} x={x - 22} y="94" width="44" height="24" rx="5" />
    <Tex x={x} y={110} anchor="middle" muted={i === 4} tex={`t_${i + 1}`} />
    {#if i < 4}<line x1={x} y1="94" x2="160" y2="32" stroke="var(--attn)" stroke-width={1 + w[i] * 9} stroke-opacity=".55" />
      <text x={(x + 160) / 2 + (i < 2 ? -10 : 8)} y="66" class="m">{w[i]}</text>
    {:else}<line x1={x} y1="94" x2="186" y2="32" class="ln dash" /><text x="250" y="70" class="m">mask</text>{/if}
  {/each}
</Figure>
