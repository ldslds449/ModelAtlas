<!-- LM head：最後的 hidden → 每個 token 的分數 → softmax → 下一個字 -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  const p = [0.05, 0.62, 0.12, 0.03, 0.15, 0.03], words = ["狗", "貓", "魚", "車", "鳥", "樹"];
</script>
<Figure viewBox="0 0 320 120" caption={"最後的向量 $h_L$ 和詞表裡每個 token 比對打分，softmax 成機率，挑出下一個字"}>
  {#each Array(6) as _, i}<rect x={8 + i * 9} y="50" width="8" height="12" class="b attn" />{/each}
  <Tex x={34} y={80} anchor="middle" tex={"h_L"} />
  <path class="arr" d="M 64 56 H 84" /><rect class="b emb" x="84" y="40" width="58" height="32" rx="5" /><Tex x={113} y={60} anchor="middle" tex={"W_{head}"} />
  <path class="arr" d="M 142 56 H 162" /><text x="152" y="48" text-anchor="middle" class="m">softmax</text>
  {#each p as v, i}
    <rect x={168 + i * 24} y={90 - v * 110} width="18" height={v * 110} class={i === 1 ? "b mlp" : "b off"} />
    <text x={177 + i * 24} y="104" text-anchor="middle" class={i === 1 ? "" : "m"}>{words[i]}</text>
  {/each}
  <text x="201" y={90 - 0.62 * 110 - 4} text-anchor="middle" class="m">62%</text>
</Figure>
