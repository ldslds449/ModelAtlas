<script>
  import Figure from "./Figure.svelte";
  const cols = ["var(--attn)", "var(--mlp)"];
</script>
<Figure title="head 怎麼分組" viewBox="0 0 320 110" caption="GQA：8 個 query head 分成 2 組，每組共用 1 個 KV head（MHA 是 8 對 8，MQA 是 8 對 1）">
  <text x="4" y="24" class="m">Q heads</text><text x="4" y="94" class="m">KV heads</text>
  {#each Array(8) as _, i}
    {@const x = 70 + i * 30}
    <rect x={x} y="10" width="22" height="20" rx="4" fill="var(--panel)" stroke={cols[i >> 2]} />
    <text x={x + 11} y="24" text-anchor="middle" class="m">{i}</text>
    <line x1={x + 11} y1="30" x2={i < 4 ? 126 : 246} y2="80" stroke={cols[i >> 2]} stroke-opacity=".6" />
  {/each}
  {#each [0, 1] as g}<rect x={g ? 220 : 100} y="80" width="52" height="22" rx="4" fill="var(--panel)" stroke={cols[g]} stroke-width="1.6" /><text x={g ? 246 : 126} y="95" text-anchor="middle">K,V {g}</text>{/each}
</Figure>
