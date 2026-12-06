<!-- Attention 的矩陣觀點：softmax(QKᵀ/√d + M) 的每一列是權重，乘上 V 得到每個 token 的輸出 -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  const N = 5, c = 16, X = 44, Y = 26;
  const z = [[0], [0.2, 1.1], [1.4, -0.3, 0.6], [0.3, 0.6, 0.9, 1.4], [1.2, -0.5, 0.2, 0.8, 1.0]];
  const P = z.map(r => { const e = r.map(Math.exp), s = e.reduce((a, b) => a + b, 0); return e.map(x => x / s); });
  const hl = 3;
</script>
<Figure title="矩陣的樣子" viewBox="0 0 320 130" caption="第 $i$ 列是第 $i$ 個 token 分給每個 key 的權重（越深越大，每列加起來是 1；右上角被 causal mask 擋掉）。整個矩陣乘上 $V$，每一列就是那個 token 的輸出">
  <Tex x={X + N * c / 2} y={16} anchor="middle" muted tex={"\\mathrm{softmax}(QK^\\top/\\sqrt d+M)"} />
  {#each P as row, i}
    <Tex x={X - 4} y={Y + i * c + 12} anchor="end" muted tex={`t_${i + 1}`} />
    {#each Array(N) as _, j}
      {#if j <= i}<rect x={X + j * c} y={Y + i * c} width={c - 2} height={c - 2} rx="2" fill="var(--attn)" fill-opacity={0.12 + row[j] * 0.85} />
      {:else}<rect x={X + j * c} y={Y + i * c} width={c - 2} height={c - 2} rx="2" class="off" />{/if}
    {/each}
  {/each}
  <rect x={X - 2} y={Y + hl * c - 2} width={N * c + 2} height={c + 2} rx="3" fill="none" stroke="var(--fg)" stroke-width="1.2" />
  <Tex x={140} y={Y + 44} anchor="middle" tex={"\\times"} />
  <text x="186" y="16" text-anchor="middle" class="m">V</text>
  {#each Array(N) as _, i}{#each Array(3) as _, j}<rect x={164 + j * 15} y={Y + i * c} width="13" height={c - 2} rx="2" class="b emb" />{/each}{/each}
  <Tex x={226} y={Y + 44} anchor="middle" tex={"="} />
  <text x="268" y="16" text-anchor="middle" class="m">輸出</text>
  {#each Array(N) as _, i}{#each Array(3) as _, j}<rect x={246 + j * 15} y={Y + i * c} width="13" height={c - 2} rx="2" class="b attn" stroke-width={i === hl ? 1.8 : 1} />{/each}{/each}
  <text x={X + N * c / 2} y="122" text-anchor="middle" class="m">第 4 列：t₄ 分給 t₁…t₄ 的權重</text>
  <text x="268" y="122" text-anchor="middle" class="m">第 4 列 = o₄</text>
</Figure>
