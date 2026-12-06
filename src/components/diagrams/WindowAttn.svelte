<!-- window attention：patch 只和同一個視窗裡的 patch 做 attention -->
<script>
  import Figure from "./Figure.svelte";
  const N = 8, c = 11, me = [5, 2];
  const inWin = (r, cc) => Math.floor(r / 4) === Math.floor(me[0] / 4) && Math.floor(cc / 4) === Math.floor(me[1] / 4);
</script>
<Figure viewBox="0 0 320 110" caption="左：window attention，每個 patch 只看同一個視窗（4×4）；右：穿插的全域層，可以看整張圖">
  {#each [0, 1] as k}
    {#each Array(N) as _, r}{#each Array(N) as _, cc}
      {@const on = k ? true : inWin(r, cc)}
      <rect x={30 + k * 160 + cc * c} y={10 + r * c} width={c - 1.5} height={c - 1.5} rx="1"
        class={r === me[0] && cc === me[1] ? "b on" : on ? "b attn" : "b off"} />
    {/each}{/each}
    {#if !k}<rect x="29" y="9" width={4 * c} height={4 * c} fill="none" stroke="var(--edge)" stroke-dasharray="3 2" />
      <rect x={29 + 4 * c} y="9" width={4 * c} height={4 * c} fill="none" stroke="var(--edge)" stroke-dasharray="3 2" />
      <rect x="29" y={9 + 4 * c} width={4 * c} height={4 * c} fill="none" stroke="var(--edge)" stroke-dasharray="3 2" />
      <rect x={29 + 4 * c} y={9 + 4 * c} width={4 * c} height={4 * c} fill="none" stroke="var(--edge)" stroke-dasharray="3 2" />{/if}
  {/each}
</Figure>
