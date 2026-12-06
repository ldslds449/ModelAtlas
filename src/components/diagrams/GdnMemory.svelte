<!-- GDN 圖 1：attention 的 KV cache 會隨長度變長；GDN 的狀態 S 固定大小 -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  const cells = [.9, .3, .6, .15, .4, .8, .25, .55, .7, .2, .95, .35, .5, .65, .1, .75];
  const rows = [[6, 28, 64, "6 個 token"], [12, 78, 114, "12 個 token：變兩倍"]];
  const grids = [[22, 64, "6 個 token"], [72, 114, "12 個 token：一樣大"]];
</script>
<Figure viewBox="0 0 320 122" title="記憶放在哪裡：會變長的 KV cache vs 固定大小的 S"
  caption={"attention 每多讀一個 token 就多存一組 K、V，文章越長佔越多記憶體；GDN 把整段前文壓進一個固定大小的矩陣 $S$（每個 head $d_k\\times d_v$），讀再多都一樣大"}>
  <text x="80" y="12" text-anchor="middle">Attention：KV cache</text>
  <text x="245" y="12" text-anchor="middle">Gated DeltaNet：狀態 S</text>
  <line x1="166" y1="4" x2="166" y2="116" class="ln dash" stroke-opacity=".5" />
  {#each rows as [n, y, ly, label]}
    <text x="8" y={y + 8} class="m">K</text><text x="8" y={y + 20} class="m">V</text>
    {#each Array(n) as _, i}
      <rect class="b attn" x={20 + i * 11} y={y} width="9" height="10" rx="1.5" />
      <rect class="b mlp" x={20 + i * 11} y={y + 12} width="9" height="10" rx="1.5" />
    {/each}
    <text x="20" y={ly} class="m">{label}</text>
  {/each}
  {#each grids as [y, ly, label]}
    {#each cells as o, i}
      <rect x={229 + (i % 4) * 8} y={y + Math.floor(i / 4) * 8} width="8" height="8" fill="var(--attn)" fill-opacity={o * .8} stroke="var(--panel)" stroke-width=".6" />
    {/each}
    <rect x="229" y={y} width="32" height="32" fill="none" stroke="var(--attn)" />
    <text x="245" y={ly} text-anchor="middle" class="m">{label}</text>
  {/each}
  <Tex x={268} y={44} muted tex={"d_k\\times d_v"} />
</Figure>
