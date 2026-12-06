<script>
  import Figure from "./Figure.svelte";
  const toks = ["我", "喜", "歡", "貓", "咪"];
</script>
<Figure viewBox="0 0 320 120" caption="目前 token 和前面幾個 token 組成 2-gram、3-gram，用多個 hash 查不同的表，接起來後由 gate 決定要注入多少到 residual">
  {#each toks as t, i}<rect x={10 + i * 30} y="8" width="26" height="22" rx="4" class={i >= 2 ? "b emb" : "b"} /><text x={23 + i * 30} y="23" text-anchor="middle">{t}</text>{/each}
  <text x="160" y="16" class="m">「貓咪」（2-gram）</text><text x="160" y="28" class="m">「歡貓咪」（3-gram）</text>
  {#each [0, 1, 2, 3] as h}
    {@const x = 20 + h * 44}
    <path class="arr" d="M 118 30 L {x + 18} 50" />
    <rect x={x} y="50" width="36" height="38" rx="3" class="b off" />
    {#each Array(5) as _, r}<rect x={x + 3} y={53 + r * 7} width="30" height="5" class={r === (h * 3 + 1) % 5 ? "on" : "off"} />{/each}
    <path class="arr" d="M {x + 18} 88 L 214 100" />
  {/each}
  <text x="20" y="104" class="m">hash 表（大小是不同的質數）</text>
  <rect class="b emb" x="214" y="90" width="96" height="20" rx="5" /><text x="262" y="104" text-anchor="middle">concat → gate</text>
</Figure>
