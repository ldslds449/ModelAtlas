<!-- 每一層的 block 類型：一格一層，顏色是類型；點圖例在計算圖上找到那種層 -->
<script>
  import { app, focusGraph, canFind } from "../lib/app.svelte.js";
  import { layerRows } from "../lib/layers.js";
  import { px } from "../lib/pixel.svelte.js";
  import Cells, { levelOf } from "./Cells.svelte";

  const rows = $derived(layerRows(app.spec));
  const count = (r, k) => r.cells.filter(c => c === k).length;
  // 連續同類型的層合併成一段文字，例如「1–3、5–7」
  const ranges = (r, k) => {
    const out = []; let a = -1;
    r.cells.forEach((c, i) => { if (c === k && a < 0) a = i; if ((c !== k || i === r.cells.length - 1) && a >= 0) { const b = c === k ? i : i - 1; out.push(a === b ? `${a + 1}` : `${a + 1}–${b + 1}`); a = -1; } });
    return out.length > 6 ? `${out.slice(0, 6).join("、")}…` : out.join("、");
  };
  const uniform = r => Object.keys(r.legend).length === 1;
  // 格子寬度用整數個「實體像素」、所有條共用同一個寬度：
  // 小數寬度（或螢幕縮放 125% 之類）會讓間距被畫成 2 / 3 個像素，看起來忽大忽小
  let avail = $state(0);
  const nMax = $derived(Math.max(1, ...rows.map(r => r.cells.length)));
  const cellW = $derived.by(() => {
    const d = px.dpr, g = Math.max(1, Math.round(2 * d));
    if (!avail) return 8;
    const c = Math.floor((Math.floor(avail * d) + g) / nMax) - g;
    return Math.max(Math.round(3 * d), Math.min(Math.round(16 * d), c)) / d;
  });
  // 標記（例如 DeepStack、N-gram）：相同說明的層合併成「第 1–3 層」
  const markGroups = r => {
    const by = new Map();
    for (const [i, txt] of Object.entries(r.marks || {})) for (const x of txt.split("、")) by.set(x, [...(by.get(x) || []), +i]);
    return [...by].map(([txt, idx]) => ({ txt, where: ranges({ cells: r.cells.map((_, j) => idx.includes(j) ? "m" : "") }, "m") }));
  };
</script>

{#if rows.length}
  <div class="strip" aria-label="每一層的 block 類型">
    <div class="row"><span></span><div class="measure" bind:clientWidth={avail}></div></div>
    {#each rows as r}
      <div class="row">
        <span class="rl">{r.label}<small>{r.cells.length} 層</small></span>
        <Cells cell={cellW} height={16} label="{r.label}：每一層的類型"
          items={r.cells.map((c, i) => ({ color: r.legend[c]?.color || "edge", solid: true, mark: !!r.marks?.[i],
            title: `第 ${i + 1} 層：${r.legend[c]?.name}${r.marks?.[i] ? " · " + r.marks[i] : ""}` }))} />
        <div class="lg">
          {#each Object.entries(r.legend) as [k, l]}
            {@const ok = l.find && canFind(l.find, !!r.vision)}
            <button type="button" class="it" disabled={!ok} onclick={() => focusGraph(l.find, !!r.vision)} title={ok ? "在計算圖上看" : ""}>
              <i class="sw l{levelOf(l)}" style:--c="var(--{l.color})"></i>{l.name} <b>× {count(r, k)}</b>
              {#if !uniform(r)}<span class="rg">第 {ranges(r, k)} 層</span>{/if}
            </button>
          {/each}
          {#each markGroups(r) as g}<span class="it mk"><i class="dot"></i>第 {g.where} 層：{g.txt}</span>{/each}
        </div>
      </div>
    {/each}
  </div>
{/if}

<style>
  .strip{display:flex;flex-direction:column;gap:8px}
  .row{display:grid;grid-template-columns:104px 1fr;gap:3px 10px;align-items:center}
  .rl{font-size:var(--fs-label);color:var(--muted);display:flex;flex-direction:column;line-height:1.2}
  .rl small{font-size:var(--fs-meta)}
  .measure{grid-column:2;height:0;max-width:720px}
  .lg{grid-column:2;display:flex;flex-wrap:wrap;gap:2px 14px;font-size:var(--fs-label)}
  .it{all:unset;display:inline-flex;align-items:center;gap:5px;cursor:pointer;color:var(--fg)}
  .it:disabled{cursor:default}
  .it:not(:disabled):hover{color:var(--accent)}
  .it:focus-visible{outline:2px solid var(--accent);border-radius:var(--r-xs)}
  .it i{width:10px;height:10px;border-radius:var(--r-xs);display:inline-block}
  /* 圖例色塊和格子一樣用高度區分變體：底部對齊、上面留淺色軌道 */
  .it i.sw{width:8px;height:12px;background:linear-gradient(to top,var(--c) var(--f),color-mix(in srgb,var(--line) 45%,transparent) var(--f))}
  .it i.l1{--f:100%} .it i.l2{--f:60%} .it i.l3{--f:30%}
  .it i.dot{border-radius:50%;background:var(--fg);width:6px;height:6px}
  .it b{font-weight:600;font-variant-numeric:tabular-nums}
  .rg{color:var(--muted);font-size:var(--fs-meta)}
  .mk{cursor:default;color:var(--muted)}
  @media (max-width:560px){ .row{grid-template-columns:1fr} .lg,.measure{grid-column:1} }
</style>
