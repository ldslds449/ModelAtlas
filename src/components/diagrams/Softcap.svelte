<!-- soft-cap：y = c·tanh(x/c) 和 y = x 的比較 -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  const X0 = 40, X1 = 230, Y0 = 62, S = 18, c = 2;   // 原點 (X0+95, Y0)，每單位 S px
  const ox = (X0 + X1) / 2;
  const pts = f => Array.from({ length: 61 }, (_, i) => { const x = -5 + i / 6; return `${ox + x * S},${Y0 - f(x) * S}`; }).join(" ");
</script>
<Figure viewBox="0 0 280 146" caption={"小的分數幾乎不變（貼著 $y=x$），大的分數被壓在 $\\pm c$ 以內（這裡 $c=2$）"}>
  <line x1={X0} y1={Y0} x2={X1} y2={Y0} class="ln" stroke-opacity=".5" /><line x1={ox} y1="6" x2={ox} y2="118" class="ln" stroke-opacity=".5" />
  <line x1={X0} y1={Y0 - c * S} x2={X1} y2={Y0 - c * S} class="ln dash" stroke="var(--rope)" /><line x1={X0} y1={Y0 + c * S} x2={X1} y2={Y0 + c * S} class="ln dash" stroke="var(--rope)" />
  <polyline points={pts(x => Math.max(-3.2, Math.min(3.2, x)))} fill="none" stroke="var(--edge)" stroke-dasharray="3 3" />
  <polyline points={pts(x => c * Math.tanh(x / c))} fill="none" stroke="var(--attn)" stroke-width="2" />
  <Tex x={X1 + 6} y={Y0 - c * S + 4} muted tex={"+c"} /><Tex x={X1 + 6} y={Y0 + c * S + 4} muted tex={"-c"} />
  <line x1="56" y1="136" x2="70" y2="136" stroke="var(--edge)" stroke-dasharray="3 3" /><Tex x={76} y={140} tex={"y=x"} muted />
  <line x1="126" y1="136" x2="140" y2="136" stroke="var(--attn)" stroke-width="2" /><Tex x={146} y={140} tex={"y=c\\tanh(x/c)"} />
</Figure>
