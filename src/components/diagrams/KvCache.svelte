<script>
  import Figure from "./Figure.svelte";
</script>
<Figure title="每一步只算新的" viewBox="0 0 320 96" caption="生成第 6 個 token 時，只算它自己的 K、V，前面 5 個直接從 cache 讀">
  {#each ["K", "V"] as r, j}
    <text x="6" y={30 + j * 30} class="m">{r}</text>
    {#each Array(6) as _, i}<rect class={i === 5 ? "b on" : "b emb"} x={24 + i * 34} y={16 + j * 30} width="28" height="22" rx="3" />{/each}
  {/each}
  <text x="180" y="88" class="m">↑ 新 token</text>
  <path class="arr" d="M 236 41 H 262" /><text x="266" y="38">attention</text><text x="266" y="50" class="m">讀全部 6 格</text>
  <text x="24" y="88" class="m">cache（隨長度變大）</text>
</Figure>
