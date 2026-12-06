<!-- GDN 圖 2：寫入是外積 k v^T 加進 S，讀出是 S^T q -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  const k = [1, .25, .7, .05], v = [.35, 1, .55, .8];
  const C = 10;
</script>
<Figure viewBox="0 0 320 118" title="S 怎麼存、怎麼讀"
  caption={"寫入：key $k$（直的）和 value $v$（橫的）做外積 $k v^\\top$，加進 $S$。讀出：用 query 乘上去得到 $S^\\top q$；$q$ 和哪個 key 越像，拿回的就越接近那個 key 存的 value"}>
  <!-- 寫入：k 在左、v 在上，中間是外積 -->
  {#each k as a, i}<rect x="14" y={34 + i * C} width={C} height={C} fill="var(--rope)" fill-opacity={a * .85} stroke="var(--rope)" stroke-width=".6" />{/each}
  {#each v as a, j}<rect x={30 + j * C} y="18" width={C} height={C} fill="var(--mlp)" fill-opacity={a * .85} stroke="var(--mlp)" stroke-width=".6" />{/each}
  <Tex x={8} y={26} anchor="middle" tex="k" /><Tex x={80} y={27} tex={"v^\\top"} />
  {#each k as a, i}{#each v as b, j}<rect x={30 + j * C} y={34 + i * C} width={C} height={C} fill="var(--attn)" fill-opacity={a * b * .85} stroke="var(--panel)" stroke-width=".6" />{/each}{/each}
  <rect x="30" y="34" width="40" height="40" fill="none" stroke="var(--attn)" />
  <Tex x={50} y={90} anchor="middle" tex={"k\\,v^\\top"} />
  <text x="50" y="108" text-anchor="middle" class="m">寫入：存一對 (k, v)</text>
  <path class="arr" d="M 76 54 H 112" /><text x="94" y="49" text-anchor="middle" class="m">加進</text>
  <!-- S -->
  {#each k as a, i}{#each v as b, j}<rect x={118 + j * C} y={34 + i * C} width={C} height={C} fill="var(--attn)" fill-opacity={.12 + a * b * .7} stroke="var(--panel)" stroke-width=".6" />{/each}{/each}
  <rect x="118" y="34" width="40" height="40" fill="none" stroke="var(--attn)" stroke-width="1.4" />
  <Tex x={138} y={26} anchor="middle" tex="S" />
  <text x="138" y="90" text-anchor="middle" class="m">也存著其他</text><text x="138" y="102" text-anchor="middle" class="m">很多對 (k, v)</text>
  <line x1="174" y1="10" x2="174" y2="112" class="ln dash" stroke-opacity=".5" />
  <!-- 讀出：q 和 k 很像 -->
  {#each [.95, .3, .65, .1] as a, i}<rect x="190" y={34 + i * C} width={C} height={C} fill="var(--rope)" fill-opacity={a * .85} stroke="var(--rope)" stroke-width=".6" />{/each}
  <Tex x={195} y={26} anchor="middle" tex="q" />
  <path class="arr" d="M 204 54 H 236" /><text x="220" y="49" text-anchor="middle" class="m">乘 S</text>
  {#each v as a, j}<rect x={242 + j * C} y="49" width={C} height={C} fill="var(--mlp)" fill-opacity={a * .85} stroke="var(--mlp)" stroke-width=".6" />{/each}
  <Tex x={262} y={42} anchor="middle" tex={"S^\\top q\\approx v"} />
  <text x="250" y="90" text-anchor="middle" class="m">讀出：q 像 k，</text><text x="250" y="102" text-anchor="middle" class="m">拿回的就像 v</text>
</Figure>
