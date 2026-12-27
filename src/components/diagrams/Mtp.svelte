<!-- Multi-Token Prediction：DeepSeek-V3 的逐級結構；cmp-mtp-types 是比較表的總覽 -->
<script>
  import Figure from "./Figure.svelte";
  let { name } = $props();
</script>

{#snippet box(x, y, w, h, cls, t)}
  <rect {x} {y} width={w} height={h} rx="3" class={cls} />
  <text x={x + w / 2} y={y + h / 2 + 3.2} text-anchor="middle" class="m">{t}</text>
{/snippet}

{#if name === "mtp-chain"}
  <Figure title="一級接一級，每級多猜一個 token" viewBox="0 0 320 168" caption="DeepSeek-V3 的做法，這裡畫 2 級。藍色是輸入的 token，紫色是主模型和 MTP 的 Transformer block，橘色是串接後的投影，青色是共用的 LM head。每一級都把 hidden 往右傳，並多讀一個 token">
    {#each [["今天", "主模型", "天氣"], ["天氣", "MTP 1", "很"], ["很", "MTP 2", "好"]] as [i, b, o], k}{@const x = 10 + k * 108}
      {@render box(x, 140, 84, 20, "b emb", i)}
      {#if k}
        <path d="M {x + 42} 139 V 121" class="arr" />{@render box(x, 100, 84, 19, "b mlp", "Norm → 串接投影")}<path d="M {x + 42} 99 V 85" class="arr" />
        <path d="M {x - 24} 73 H {x - 12} V 109 H {x - 2}" class="arr" fill="none" />
      {:else}<path d="M {x + 42} 139 V 85" class="arr" />{/if}
      {@render box(x, 62, 84, 21, "b attn", b)}<path d="M {x + 42} 61 V 51" class="arr" />
      {@render box(x, 31, 84, 18, "b norm", "LM head（共用）")}<path d="M {x + 42} 30 V 20" class="arr" /><text x={x + 42} y="14" text-anchor="middle" class="m">{o}</text>
    {/each}
  </Figure>
{:else if name === "cmp-mtp-types"}
  <Figure title="後面的預測從哪裡來" viewBox="0 0 320 176" tall caption="紫色是主模型，橘色是額外的模組，藍色是猜出的 token。平行 head 互相看不到；逐級 MTP 每級有自己的權重；重複同一層則一直用同一個模組；外接 assistant 另外載入，讀主模型的 KV cache">
    <text x="4" y="24" class="m">平行 head</text>{@render box(76, 10, 46, 22, "b attn", "主模型")}
    {#each [0, 1, 2] as k}{@render box(158, 4 + k * 13, 46, 11, "b mlp", "")}<text x="181" y={12.4 + k * 13} text-anchor="middle" class="m" style:font-size="8px">head {k + 1}</text><path d="M 123 21 L 155 {9.5 + k * 13}" class="arr" /><path d="M 206 {9.5 + k * 13} H 226" class="arr" /><circle cx="233" cy={9.5 + k * 13} r="4" class="b emb" />{/each}
    {#each [["逐級 MTP", ["MTP 1", "MTP 2", "MTP 3"]], ["重複同一層", ["MTP", "MTP", "MTP"]]] as [t, m], r}{@const y = 58 + r * 44}
      <text x="4" y={y + 14} class="m">{t}</text>{@render box(76, y, 46, 22, "b attn", "主模型")}
      {#each m as b, k}{@const x = 140 + k * 60}<path d="M {x - 17} {y + 11} H {x - 2}" class="arr" />{@render box(x, y, 42, 22, r && k ? "b mlp dash" : "b mlp", b)}<circle cx={x + 21} cy={y + 30} r="4" class="b emb" />{/each}
    {/each}
    <text x="4" y="160" class="m">外接 assistant</text>{@render box(76, 146, 46, 22, "b attn", "主模型")}<path d="M 123 157 H 178" class="arr" /><text x="150" y="152" text-anchor="middle" class="m">KV</text>{@render box(181, 146, 82, 22, "b mlp", "4 層小模型")}<path d="M 264 157 H 280" class="arr" /><circle cx="288" cy="157" r="4" class="b emb" /><circle cx="299" cy="157" r="4" class="b emb" /><circle cx="310" cy="157" r="4" class="b emb" />
  </Figure>
{/if}
