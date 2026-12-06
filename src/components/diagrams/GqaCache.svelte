<!-- MHA / GQA / MQA：同樣 8 個 query head，KV cache 只看 KV head 數 -->
<script>
  import Figure from "./Figure.svelte";
  const rows = [["MHA", 8], ["GQA", 2], ["MQA", 1]];
</script>
<Figure title="KV cache 省多少" viewBox="0 0 320 96" caption="三種都是 8 個 query head。每個 token 要存的 K、V 只和 KV head 數成正比：GQA（8 對 2）是 MHA 的 1/4，MQA 是 1/8">
  {#each rows as [name, n], r}
    {@const y = 8 + r * 28}
    <text x="4" y={y + 15}>{name}</text>
    {#each Array(n) as _, i}<rect x={48 + i * 24} y={y} width="20" height="20" rx="3" class="b emb" /><text x={58 + i * 24} y={y + 14} text-anchor="middle" class="m">{i}</text>{/each}
    <text x={48 + n * 24 + 6} y={y + 14} class="m">{n} 組 K、V · {+(n / 8 * 100).toFixed(1)}%</text>
  {/each}
</Figure>
