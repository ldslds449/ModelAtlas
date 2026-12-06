<!-- MLA：hidden → 壓成 latent c_KV（+ 共用的 RoPE key）存進 cache → 展開成每個 head 的 K、V -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  const heads = [0, 1, 2, 3];
  const hy = i => 22 + i * 34;
</script>
<Figure viewBox="0 0 344 184" caption={"MLA：K、V 先壓成很小的 latent $c^{KV}$（加一小段所有 head 共用的 RoPE key $k^R$）存進 cache；用的時候再展開成每個 head 各自的 $k_i$、$v_i$"}>
  <!-- hidden -->
  <rect class="b emb" x="4" y="52" width="26" height="64" rx="4" />
  <Tex x={17} y={88} anchor="middle" tex="h" />
  <text x="17" y="130" text-anchor="middle" class="m">hidden</text>
  <!-- 壓縮 -->
  <path class="arr" d="M 30 70 H 86" /><Tex x={34} y={64} muted tex={"W^{DKV}"} />
  <path class="arr" d="M 30 104 H 86" /><Tex x={34} y={98} muted tex={"W^{KR}"} />
  <!-- cache 裡存的東西 -->
  <rect x="78" y="40" width="64" height="90" rx="6" fill="none" stroke="var(--accent)" stroke-dasharray="3 3" />
  <rect class="b attn" x="88" y="59" width="44" height="22" rx="3" stroke-width="1.6" />
  <Tex x={110} y={74} anchor="middle" tex={"c^{KV}"} />
  <rect class="b rope" x="88" y="96" width="44" height="16" rx="3" />
  <Tex x={110} y={108} anchor="middle" muted tex={"k^{R}"} />
  <text x="110" y="144" text-anchor="middle" class="m">KV cache 只存這兩個</text>
  <text x="110" y="155" text-anchor="middle" class="m">（例：512 + 64 維）</text>
  <!-- 展開 -->
  <Tex x={170} y={12} anchor="middle" muted tex={"W^{UK}_i,\\ W^{UV}_i\\ \\text{展開}"} />
  {#each heads as i}
    <path class="ln" d="M 132 70 C 160 70, 170 {hy(i) + 8}, 204 {hy(i) + 8}" stroke-opacity=".7" />
    <path class="ln dash" d="M 132 104 C 160 104, 180 {hy(i) + 8}, 234 {hy(i) + 8}" stroke="var(--rope)" stroke-opacity=".5" />
    <rect class="b attn" x="204" y={hy(i)} width="30" height="16" rx="2" />
    <rect class="b rope" x="234" y={hy(i)} width="10" height="16" rx="2" />
    <Tex x={219} y={hy(i) + 12} anchor="middle" muted tex={`k_${i}`} />
    <rect class="b mlp" x="250" y={hy(i)} width="32" height="16" rx="2" />
    <Tex x={266} y={hy(i) + 12} anchor="middle" muted tex={`v_${i}`} />
    <text x="288" y={hy(i) + 12} class="m">head {i}</text>
  {/each}
  <text x="342" y="178" text-anchor="end" class="m">每個 head 的 K、V 都不同（K 尾端是共用的 RoPE 段）</text>
</Figure>
