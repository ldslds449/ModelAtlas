<!-- partial RoPE：head 維度只有前 r 維旋轉 -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  const n = 16, r = 4, w = 17;
</script>
<Figure viewBox="0 0 320 96" caption={"一個 head 的 $d$ 維裡，只有前 $r$ 維依位置旋轉（帶位置資訊），其餘維度原封不動（只比內容）"}>
  {#each Array(n) as _, i}
    <rect x={10 + i * (w + 1)} y="30" width={w} height="22" rx="2" class={i < r ? "b rope" : "b emb"} />
    {#if i < r}<text x={10 + i * (w + 1) + w / 2} y="45" text-anchor="middle" class="m">↻</text>{/if}
  {/each}
  <path class="ln" d="M 10 62 V 68 H {10 + r * (w + 1) - 1} V 62" stroke="var(--rope)" />
  <Tex x={10 + r * (w + 1) / 2} y={84} anchor="middle" tex={"r"} />
  <text x={10 + r * (w + 1) / 2} y="22" text-anchor="middle" class="m">旋轉（位置）</text>
  <path class="ln" d="M {10 + r * (w + 1)} 62 V 68 H {10 + n * (w + 1) - 1} V 62" stroke="var(--emb)" />
  <Tex x={10 + (r + n) * (w + 1) / 2} y={84} anchor="middle" tex={"d-r"} />
  <text x={10 + (r + n) * (w + 1) / 2} y="22" text-anchor="middle" class="m">不變（內容）</text>
</Figure>
