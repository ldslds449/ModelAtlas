<!-- 跨層 KV 共用：後段層只算 Q，讀前面同類層的 K、V -->
<script>
  import Figure from "./Figure.svelte";
  const types = ["L", "L", "L", "L", "G", "L", "L", "L", "L", "G"], own = 5;
  const X = 16, s = 30, cx = i => X + i * s + 13;
</script>
<Figure title="誰算 K、V，誰直接拿" viewBox="0 0 320 122" caption="10 層、每 5 層一層全域（G），其他是局部（L）。前 5 層各自算 K、V 並存進 cache；後 5 層只算 Q，局部層讀第 4 層的 K、V，全域層讀第 5 層的，KV cache 只要存一半">
  {#each types as t, i}
    <rect x={X + i * s} y="10" width="26" height="22" rx="4" class={t === "G" ? "b attn" : "b emb"} stroke-width={i >= own ? 1 : 1.4} stroke-dasharray={i >= own ? "3 2" : undefined} />
    <text x={cx(i)} y="25" text-anchor="middle">{t}</text>
    <text x={cx(i)} y="44" text-anchor="middle" class="m">{i + 1}</text>
    {#if i < own}
      <rect x={X + i * s + 3} y="54" width="20" height="16" rx="3" class="b mlp" /><text x={cx(i)} y="66" text-anchor="middle" class="m">KV</text>
      <path class="ln" d="M {cx(i)} 47 V 54" />
    {:else}
      <path class="arr" stroke={types[i] === "G" ? "var(--attn)" : "var(--emb)"} d="M {cx(i)} {types[i] === "G" ? 96 : 84} V 48" />
    {/if}
  {/each}
  <path class="ln" stroke="var(--emb)" d="M {cx(3)} 70 V 84 H {cx(8)}" />
  <path class="ln" stroke="var(--attn)" d="M {cx(4)} 70 V 96 H {cx(9)}" />
  <text x={X + 2.5 * s} y="116" text-anchor="middle" class="m">自己算 K、V（存 cache）</text>
  <text x={X + 7.5 * s} y="116" text-anchor="middle" class="m">只算 Q，讀前面的 K、V</text>
</Figure>
