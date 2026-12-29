<!--
  圖解（SVG）裡的 LaTeX 標籤：用法和 <text> 一樣給 x、y（基線）和 anchor，內容寫 LaTeX。
    <Tex x={97} y={28} anchor="middle" tex={"W_{gate}"} />
  KaTeX 排好的 HTML 放在 foreignObject 裡；字的大小跟著 SVG 縮放。muted = 灰色小字（同 class="m"）。
-->
<script>
  import "katex/dist/katex.min.css";
  import { tex as render } from "../../lib/math.js";
  let { x = 0, y = 0, tex = "", anchor = "start", muted = false, size = undefined } = $props();
  const fs = $derived(size ?? (muted ? 9 : 10));
  const W = 240;
  // foreignObject 的左上角：依 anchor 對齊；高度留上下標的空間，讓基線大約落在 y
  const fx = $derived(anchor === "middle" ? x - W / 2 : anchor === "end" ? x - W : x);
  const fy = $derived(y - fs * 1.6);
</script>

<foreignObject x={fx} y={fy} width={W} height={fs * 2.4} class="tex-fo">
  <div class="tx {anchor}" class:muted style:font-size="{fs}px">{@html render(tex)}</div>
</foreignObject>

<style>
  .tex-fo{overflow:visible;pointer-events:none}
  .tx{display:flex;height:100%;align-items:center;color:var(--fg);line-height:1;white-space:nowrap}
  .tx.middle{justify-content:center}
  .tx.end{justify-content:flex-end}
  .tx.muted{color:var(--muted)}
  .tx :global(.katex){font-size:1.3em}
  .tx.muted :global(.katex){font-size:1.15em}
</style>
