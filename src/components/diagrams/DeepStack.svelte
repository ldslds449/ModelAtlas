<!-- DeepStack：ViT 中間幾層的輸出分別加到 LLM 的前幾層 -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  const vit = [0, 1, 2, 3, 4, 5], taps = [1, 3, 5];
</script>
<Figure viewBox="0 0 320 120" caption="一般只把 ViT 最後一層交給語言模型；DeepStack 再把中間幾層（淺層有細節、深層有語意）分別加到語言模型的前幾層">
  <text x="40" y="10" text-anchor="middle" class="m">ViT</text><text x="250" y="10" text-anchor="middle" class="m">語言模型</text>
  {#each vit as i}<rect x="10" y={100 - i * 15} width="60" height="12" rx="3" class="b attn" />{/each}
  {#each Array(6) as _, i}<rect x="220" y={100 - i * 15} width="60" height="12" rx="3" class="b emb" />{/each}
  {#each taps as t, j}
    <path class="arr" d={`M 70 ${106 - t * 15} C 140 ${106 - t * 15}, 150 ${106 - j * 15}, 220 ${106 - j * 15}`} stroke="var(--mlp)" />
    <Tex x={145} y={j === 2 ? 22 : 106 - t * 15 - 8 + j * 6} anchor="middle" muted tex={`\\text{Merger}_{${j}}`} />
  {/each}
  <Tex x={300} y={110} muted tex={"\\ell_0"} />
</Figure>
