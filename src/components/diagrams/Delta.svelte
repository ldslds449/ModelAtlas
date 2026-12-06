<!-- GDN 圖 5：一個 token 的完整流程：衰減 → 讀舊值算差 → 只寫入差 → 讀出 -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  const steps = [["S_{t-1}", "b", "上一步的記憶"], ["\\times\\,\\alpha", "b norm", "① 整體衰減"], ["\\tilde S", "b", "淡掉後的記憶"],
    ["e=v-\\tilde S^\\top k", "b attn", "② 用 k 讀出舊值，算差"], ["+\\,\\beta\\,k\\,e^\\top", "b attn", "③ 只把差寫回去"], ["S_t", "b", "④ 輸出 y = Sₜᵀ q"]];
</script>
<Figure viewBox="0 0 320 128" title="合起來：一個 token 的完整流程"
  caption={"每個 token 依序做這四步；所有運算只用到固定大小的 $S$，和前面有幾個 token 無關"}>
  {#each steps as [t, cls, label], i}
    {@const x = 4 + (i % 3) * 108}
    {@const y = i < 3 ? 10 : 76}
    <rect class={cls} x={x} y={y} width="96" height="28" rx="5" /><Tex x={x + 48} y={y + 18} anchor="middle" tex={t} />
    <text x={x + 48} y={y + 42} text-anchor="middle" class="m">{label}</text>
    {#if i % 3 < 2}<path class="arr" d="M {x + 96} {y + 14} h 12" />{/if}
  {/each}
  <path class="arr" d="M 304 38 V 64 H 52 V 76" />
</Figure>
