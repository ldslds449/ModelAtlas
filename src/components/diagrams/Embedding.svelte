<!-- token embedding：token id 查表取出一列 -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  const rows = 7, hit = 3;
</script>
<Figure viewBox="0 0 320 120" caption={"文字先切成 token、換成編號；用編號在 $V\\times H$ 的表裡取出第幾列，就是這個 token 的向量"}>
  <rect class="b" x="6" y="44" width="46" height="24" rx="4" /><text x="29" y="60" text-anchor="middle">「貓」</text>
  <path class="arr" d="M 52 56 H 70" /><rect class="b" x="70" y="44" width="54" height="24" rx="4" /><text x="97" y="60" text-anchor="middle" class="mono">id 2875</text>
  <path class="arr" d={`M 124 56 C 136 56 136 ${18 + hit * 13} 146 ${18 + hit * 13}`} />
  {#each Array(rows) as _, i}<rect x="146" y={12 + i * 13} width="90" height="11" rx="1" class={i === hit ? "b emb" : "b off"} />{/each}
  <text x="191" y="9" text-anchor="middle" class="m">embedding 表</text>
  <Tex x={191} y={116} anchor="middle" muted tex={"V \\times H"} />
  <path class="arr" d={`M 236 ${18 + hit * 13} H 254`} />
  {#each Array(6) as _, i}<rect x={256 + i * 10} y={12 + hit * 13} width="9" height="11" class="b emb" />{/each}
  <Tex x={286} y={70} anchor="middle" tex={"h_0"} />
</Figure>
