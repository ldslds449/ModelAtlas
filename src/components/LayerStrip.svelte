<!-- 每一層的 block 類型：一格一層，顏色是類型；點圖例在計算圖上找到那種層 -->
<script>
  import { app, focusGraph, canFind } from "../lib/app.svelte.js";
  import { layerRows } from "../lib/layers.js";

  const rows = $derived(layerRows(app.spec));
  const count = (r, k) => r.cells.filter(c => c === k).length;
  // 連續同類型的層合併成一段文字，例如「1–3、5–7」
  const ranges = (r, k) => {
    const out = []; let a = -1;
    r.cells.forEach((c, i) => { if (c === k && a < 0) a = i; if ((c !== k || i === r.cells.length - 1) && a >= 0) { const b = c === k ? i : i - 1; out.push(a === b ? `${a + 1}` : `${a + 1}–${b + 1}`); a = -1; } });
    return out.length > 6 ? `${out.slice(0, 6).join("、")}…` : out.join("、");
  };
  const uniform = r => Object.keys(r.legend).length === 1;
  // 標記（例如 DeepStack、N-gram）：相同說明的層合併成「第 1–3 層」
  const markGroups = r => {
    const by = new Map();
    for (const [i, txt] of Object.entries(r.marks || {})) for (const x of txt.split("、")) by.set(x, [...(by.get(x) || []), +i]);
    return [...by].map(([txt, idx]) => ({ txt, where: ranges({ cells: r.cells.map((_, j) => idx.includes(j) ? "m" : "") }, "m") }));
  };
</script>

{#if rows.length}
  <div class="strip" aria-label="每一層的 block 類型">
    {#each rows as r}
      <div class="row">
        <span class="rl">{r.label}<small>{r.cells.length} 層</small></span>
        <div class="cells" style:--n={r.cells.length}>
          {#each r.cells as c, i}
            <span class="c" class:mark={r.marks?.[i]} style:background="var(--{r.legend[c]?.color || 'edge'})"
              title="第 {i + 1} 層：{r.legend[c]?.name}{r.marks?.[i] ? ' · ' + r.marks[i] : ''}"></span>
          {/each}
        </div>
        <div class="lg">
          {#each Object.entries(r.legend) as [k, l]}
            {@const ok = l.find && canFind(l.find, !!r.vision)}
            <button type="button" class="it" disabled={!ok} onclick={() => focusGraph(l.find, !!r.vision)} title={ok ? "在計算圖上看" : ""}>
              <i style:background="var(--{l.color})"></i>{l.name} <b>× {count(r, k)}</b>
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
  .row{display:grid;grid-template-columns:78px 1fr;gap:3px 10px;align-items:center}
  .rl{font-size:.75rem;color:var(--muted);display:flex;flex-direction:column;line-height:1.2}
  .rl small{font-size:.68rem;opacity:.8}
  .cells{display:grid;grid-template-columns:repeat(var(--n),minmax(0,1fr));gap:2px;max-width:720px;height:16px}
  .c{border-radius:2px;min-width:2px;position:relative;opacity:.85}
  .c:hover{opacity:1;outline:1.5px solid var(--fg)}
  .c.mark::after{content:"";position:absolute;left:50%;top:-6px;width:5px;height:5px;border-radius:50%;background:var(--fg);transform:translateX(-50%)}
  .lg{grid-column:2;display:flex;flex-wrap:wrap;gap:2px 14px;font-size:.78rem}
  .it{all:unset;display:inline-flex;align-items:center;gap:5px;cursor:pointer;color:var(--fg)}
  .it:disabled{cursor:default}
  .it:not(:disabled):hover{color:var(--accent)}
  .it:focus-visible{outline:2px solid var(--accent);border-radius:3px}
  .it i{width:9px;height:9px;border-radius:2px;display:inline-block}
  .it i.dot{border-radius:50%;background:var(--fg);width:6px;height:6px}
  .it b{font-weight:600;font-variant-numeric:tabular-nums}
  .rg{color:var(--muted);font-size:.72rem}
  .mk{cursor:default;color:var(--muted)}
  @media (max-width:560px){ .row{grid-template-columns:1fr} .lg{grid-column:1} }
</style>
