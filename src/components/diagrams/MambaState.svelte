<!-- Mamba-2：固定大小的狀態，每個 token 更新一次 -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  const X = 14, s = 76, w = 44;
</script>
<Figure title="一個固定大小的狀態" viewBox="0 0 320 124" caption="每讀一個 token，狀態 $s$ 用 $\bar A_t$ 保留一部分舊內容、用 $\bar B_t$ 寫入新內容，再用 $C_t$ 讀出 $y_t$。係數都從當前 token 算出來（選擇性）；序列再長，狀態都一樣大">
  {#each Array(4) as _, t}
    {@const x = X + t * s}
    <rect {x} y="44" width={w} height="32" rx="5" class="b norm" /><Tex x={x + w / 2} y={64} anchor="middle" tex={`s_${t}`} />
    {#if t < 3}<path class="arr" d="M {x + w} 60 H {x + s}" /><Tex x={x + w + 16} y={54} anchor="middle" muted tex={`\\bar A_${t + 1}`} />{/if}
    {#if t > 0}
      <path class="arr" d="M {x + w / 2} 104 V 76" /><Tex x={x + w / 2} y={118} anchor="middle" tex={`x_${t}`} /><Tex x={x + w / 2 + 4} y={94} muted tex={`\\bar B_${t}`} />
      <path class="arr" d="M {x + w / 2} 44 V 24" /><Tex x={x + w / 2} y={16} anchor="middle" tex={`y_${t}`} /><Tex x={x + w / 2 + 4} y={38} muted tex={`C_${t}`} />
    {/if}
  {/each}
  <path class="arr dash" d="M {X + 3 * s + w} 60 H {X + 3 * s + w + 22}" /><text x={X + 3 * s + w + 26} y="64" class="m">…</text>
  <text x={X + w / 2} y="92" text-anchor="middle" class="m">初始</text>
</Figure>
