<script>
  import Figure from "./Figure.svelte";
  const N = 6, c = 14;
</script>
<Figure viewBox="0 0 320 110" caption="圖片切成 patch，每個 patch 是一個 token；Qwen-VL 再把相鄰 2×2 個 patch 合併成 1 個 token">
  {#each Array(N) as _, i}{#each Array(N) as _, j}
    <rect x={10 + j * c} y={10 + i * c} width={c - 1} height={c - 1} class="b rope" opacity={((i >> 1) + (j >> 1)) % 2 ? 0.55 : 1} />
  {/each}{/each}
  <text x="10" y="106" class="m">36 個 patch</text>
  <path class="arr" d="M 104 52 H 132" /><text x="104" y="44" class="m">ViT</text>
  <path class="arr" d="M 200 52 H 228" /><text x="196" y="44" class="m">2×2 合併</text>
  {#each Array(N) as _, i}{#each Array(N) as _, j}<rect x={136 + j * 10} y={22 + i * 10} width="9" height="9" class="b attn" />{/each}{/each}
  {#each Array(3) as _, i}{#each Array(3) as _, j}<rect x={234 + j * 22} y={20 + i * 22} width="20" height="20" rx="2" class="b emb" />{/each}{/each}
  <text x="234" y="106" class="m">9 個影像 token</text>
</Figure>
