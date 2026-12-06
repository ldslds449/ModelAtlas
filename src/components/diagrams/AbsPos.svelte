<!-- 學習式位置 embedding：token embedding + 位置 embedding -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  const toks = ["我", "愛", "貓"];
</script>
<Figure viewBox="0 0 320 112" caption={"每個位置有一個學出來的向量，和 token 的向量相加；位置的數量在訓練時就固定了"}>
  {#each toks as t, i}
    {@const x = 20 + i * 96}
    <rect class="b emb" x={x} y="8" width="70" height="22" rx="4" /><text x={x + 35} y="23" text-anchor="middle">「{t}」的向量</text>
    <text x={x + 35} y="44" text-anchor="middle">+</text>
    <rect class="b rope" x={x} y="50" width="70" height="22" rx="4" /><Tex x={x + 35} y={66} anchor="middle" tex={`\\text{位置 }${i}`} />
    <path class="arr" d={`M ${x + 35} 72 V 84`} />
    <rect class="b" x={x} y="84" width="70" height="22" rx="4" /><Tex x={x + 35} y={100} anchor="middle" tex={`h_0^{(${i})}`} />
  {/each}
</Figure>
