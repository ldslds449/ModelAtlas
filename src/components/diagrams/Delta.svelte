<script>
  import Figure from "./Figure.svelte";
  const steps = [["S₍t−1₎", "b"], ["× α", "b norm"], ["S̃", "b"], ["e = v − S̃ᵀk", "b attn"], ["+ β·k eᵀ", "b attn"], ["S_t", "b"]];
</script>
<Figure viewBox="0 0 320 112" caption="每個 token：舊狀態先衰減，再只寫入「新值和目前記得的值」的差（delta rule）；輸出 y = S_tᵀ q">
  {#each steps as [t, cls], i}
    {@const x = 4 + (i % 3) * 108}
    {@const y = i < 3 ? 14 : 70}
    <rect class={cls} x={x} y={y} width="96" height="28" rx="5" /><text x={x + 48} y={y + 18} text-anchor="middle" class="mono">{t}</text>
    {#if i % 3 < 2}<path class="arr" d="M {x + 96} {y + 14} h 12" />{/if}
  {/each}
  <path class="arr" d="M 268 42 V 52 H 52 V 70" />
  <text x="160" y="65" text-anchor="middle" class="m">用 key 讀出舊值</text>
</Figure>
