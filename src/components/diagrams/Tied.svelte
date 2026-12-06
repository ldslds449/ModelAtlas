<!-- tied embedding：同一張表，輸入查列、輸出乘轉置 -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
</script>
<Figure viewBox="0 0 320 110" caption={"輸入用表查出 token 的向量，輸出用同一張表的轉置 $W_{emb}^\\top$ 算每個 token 的分數：省下一整張表"}>
  <text x="34" y="30" text-anchor="middle">token</text><path class="arr" d="M 56 26 H 108" /><text x="82" y="20" text-anchor="middle" class="m">查表</text>
  <rect class="b emb" x="110" y="10" width="100" height="70" rx="6" stroke-width="1.6" /><Tex x={160} y={50} anchor="middle" tex={"W_{emb}"} />
  <text x="160" y="96" text-anchor="middle" class="m">同一張 V × H 的表</text>
  <path class="arr" d="M 212 26 H 262" /><text x="286" y="30" text-anchor="middle">向量</text>
  <path class="arr" d="M 262 64 H 212" stroke-dasharray="3 3" /><text x="290" y="68" text-anchor="middle">最後的 h</text>
  <path class="arr" d="M 108 64 H 56" stroke-dasharray="3 3" /><text x="30" y="68" text-anchor="middle">分數</text>
  <Tex x={82} y={58} anchor="middle" muted tex={"W_{emb}^\\top"} />
</Figure>
