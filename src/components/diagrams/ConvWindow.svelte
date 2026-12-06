<!-- 因果短卷積：長度 3 的 kernel 沿序列滑動，只讀目前和前面的 token -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  const N = 7, X = 50, s = 38, t = 4, k = 3;
  const cx = i => X + i * s + 15;
</script>
<Figure title="視窗沿序列滑動" viewBox="0 0 320 118" caption="長度 3 的因果 kernel：$y_5=w_0x_5+w_1x_4+w_2x_3$。下一步整個視窗右移一格（虛線）。每個 channel 有自己的一組 $w$，只看目前和前 2 個 token">
  <text x="4" y="46" class="m">輸入</text><text x="4" y="102" class="m">輸出</text>
  <rect x={X + (t - k + 1) * s - 5} y="28" width={(k - 1) * s + 40} height="30" rx="6" fill="none" stroke="var(--attn)" stroke-width="1.5" />
  <rect x={X + (t - k + 2) * s - 3} y="26" width={(k - 1) * s + 36} height="34" rx="7" fill="none" stroke="var(--attn)" stroke-opacity=".5" stroke-dasharray="3 3" />
  {#each Array(N) as _, i}
    <rect x={X + i * s} y="32" width="30" height="22" rx="4" class={i <= t ? "b emb" : "b off"} />
    <Tex x={cx(i)} y={47} anchor="middle" muted={i > t} tex={`x_${i + 1}`} />
    {#if i >= t - k + 1 && i <= t}
      <Tex x={cx(i)} y={20} anchor="middle" muted tex={`w_${t - i}`} />
      <path class="arr" d="M {cx(i)} 54 L {cx(t) + (i - t) * 5} 86" stroke="var(--attn)" />
    {/if}
    <rect x={X + i * s} y="86" width="30" height="22" rx="4" class={i <= t ? "b attn" : "b off"} stroke-width={i === t ? 1.8 : 1} />
    <Tex x={cx(i)} y={101} anchor="middle" muted={i !== t} tex={`y_${i + 1}`} />
  {/each}
</Figure>
