<script>
  import Figure from "./Figure.svelte";
  const cols = [["Pre-LN", ["Norm", "Block", "+"]], ["Post-LN", ["Block", "+", "Norm"]]];
</script>
<Figure title="Norm 放在哪" viewBox="0 0 320 132" caption="Pre-LN 的 residual 路徑（虛線）上沒有 norm；Post-LN 在加完之後才 normalize">
  {#each cols as [title, steps], k}
    {@const x = 40 + k * 160}
    <text x={x + 40} y="10" text-anchor="middle" class="m">{title}</text>
    <path class="arr" d="M {x + 40} 16 V 26" />
    {#each steps as s, i}
      {@const y = 26 + i * 34}
      {#if s === "+"}<circle cx={x + 40} cy={y + 11} r="10" class="b" /><text x={x + 40} y={y + 15} text-anchor="middle">+</text>
      {:else}<rect x={x + 8} y={y} width="64" height="22" rx="5" class={s === "Norm" ? "b norm" : "b attn"} /><text x={x + 40} y={y + 15} text-anchor="middle">{s}</text>{/if}
      {#if i < 2}<path class="arr" d="M {x + 40} {y + 22} V {y + 34}" />{/if}
    {/each}
    <path class="ln dash" d="M {x + 40} 20 H {x - 16} V {k ? 71 : 71} H {x + 30}" />
    <path class="arr" d="M {x + 40} 118 V 128" />
  {/each}
</Figure>
