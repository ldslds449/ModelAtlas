<!-- 記憶體 vs 序列長度：全域 attention 線性成長、sliding window 到 w 就停、固定狀態（Mamba / GDN）不變 -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  const x0 = 40, x1 = 222, y0 = 100, y1 = 14, w = 96;
</script>
<Figure title="記憶體怎麼長" viewBox="0 0 320 124" caption="全域 attention 的 KV cache 跟著長度一直變大；sliding window 存滿 $w$ 個 token 就不再長；Mamba、GDN 這類固定大小的狀態從頭到尾一樣大">
  <path class="arr" d="M {x0} {y0} H {x1 + 10}" /><path class="arr" d="M {x0} {y0} V {y1 - 6}" />
  <text x={x1 + 10} y={y0 + 14} text-anchor="end" class="m">序列長度</text>
  <text x={x0 - 4} y={y1 + 4} text-anchor="end" class="m">記憶體</text>
  <line x1={x0} y1={y0} x2={x1} y2={y1 + 6} stroke="var(--attn)" stroke-width="2" />
  <polyline points="{x0},{y0} {x0 + w},{y0 - 36} {x1},{y0 - 36}" fill="none" stroke="var(--attn-2)" stroke-width="2" stroke-dasharray="5 3" />
  <line x1={x0} y1={y0 - 12} x2={x1} y2={y0 - 12} stroke="var(--norm)" stroke-width="2" />
  <line x1={x0 + w} y1={y0} x2={x0 + w} y2={y0 - 36} class="ln dash" stroke-opacity=".5" /><Tex x={x0 + w} y={y0 + 12} anchor="middle" muted tex="w" />
  <text x={x1 + 6} y={y1 + 10}>全域 attention</text>
  <text x={x1 + 6} y={y0 - 32}>sliding window</text>
  <text x={x1 + 6} y={y0 - 8}>固定狀態</text>
</Figure>
