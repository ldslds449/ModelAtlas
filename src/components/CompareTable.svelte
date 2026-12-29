<!-- 術語比較表（src/lib/comparisons.js）：第一欄的術語可以點開；目前模型用到的列會標出來 -->
<script>
  import { app, openGlossary } from "../lib/app.svelte.js";
  import index from "../lib/glossaryIndex.js?computed";
  import { pages } from "../lib/pages.svelte.js";
  import { shortName } from "../lib/glossarySections.js";
  import MathText from "./MathText.svelte";
  import Diagram from "./diagrams/Diagram.svelte";
  import Evolution from "./Evolution.svelte";

  const TERM_BY_ID = new Map(index.terms.map(t => [t.id, t]));
  const full = $derived(pages.views.full);
  let { table, headingLevel = 2, figure = true } = $props();
  const rows = $derived(table.rows.map(r => {
    const t = r.term ? TERM_BY_ID.get(r.term) : null;
    return { ...r, t, label: r.name ?? (t ? shortName(t) : ""), full: t && !r.name && shortName(t) !== t.name ? t.name : "", used: !!t && !!full?.applies(full.TERM_BY_ID.get(t.id), app.spec) };
  }));
</script>

<section class="cmp">
  <svelte:element this={"h" + headingLevel} class="ttl">{table.title}</svelte:element>
  <p class="intro"><MathText text={table.intro} /></p>
  {#if figure && table.diagram}<div class="fig"><Diagram name={table.diagram} /></div>{/if}
  {#if table.evolution}<Evolution evo={table.evolution} headingLevel={headingLevel + 1} />{/if}
  <div class="scroll" role="region" aria-label={table.title} tabindex="0">
    <table>
      <thead><tr><th scope="col" class="corner"></th>{#each table.cols as c}<th scope="col">{c}</th>{/each}</tr></thead>
      <tbody>
        {#each rows as r}
          <tr class:used={r.used}>
            <th scope="row">
              {#if r.t}<button type="button" class="name" onclick={() => openGlossary({ term: r.t.id })}>{r.label}</button>{:else}<span class="name plain">{r.label}</span>{/if}
              {#if r.full}<span class="full">{r.full}</span>{/if}
              {#if r.used}<span class="badge" title="目前載入的模型用到這個設計">這個模型</span>{/if}
            </th>
            {#each r.cells as c}<td><MathText text={c} /></td>{/each}
          </tr>
        {/each}
      </tbody>
    </table>
  </div>
</section>

<style>
  .cmp{display:flex;flex-direction:column;gap:10px;min-width:0}
  .ttl{margin:0;font-size:var(--fs-title);font-weight:500}
  .intro{margin:0;color:var(--muted);line-height:1.7}
  .fig{max-width:760px}
  /* position:relative：KaTeX 的 .katex-mathml 是 absolute，不然會跑出捲動框、把整頁撐寬 */
  .scroll{position:relative;overflow:auto;border:1px solid var(--line);border-radius:var(--r);background:var(--panel);max-width:100%}
  .scroll:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
  table{border-collapse:separate;border-spacing:0;font-size:var(--fs-label);min-width:100%}
  th,td{padding:8px 12px;text-align:left;vertical-align:top;border-bottom:1px solid var(--line);line-height:1.55}
  tbody tr:last-child > *{border-bottom:none}
  thead th{position:sticky;top:0;z-index:1;background:var(--bg);color:var(--muted);font-weight:500;white-space:nowrap}
  td{min-width:9em;max-width:22em}
  /* 第一欄（名稱）橫向捲動時固定在左邊 */
  tbody th, .corner{position:sticky;left:0;background:var(--panel);z-index:1;min-width:9em;max-width:14em;border-right:1px solid var(--line)}
  .corner{background:var(--bg);z-index:2}
  tbody th{font-weight:400;display:table-cell}
  .name{all:unset;cursor:pointer;font-weight:500;color:var(--fg);text-decoration:underline;text-decoration-color:var(--line);text-underline-offset:3px}
  .name:hover{text-decoration-color:currentColor}
  .name:focus-visible{outline:2px solid var(--accent);border-radius:var(--r-xs)}
  .name.plain{cursor:default;text-decoration:none}
  .full{display:block;color:var(--muted);font-size:var(--fs-meta)}
  .badge{display:inline-block;margin-top:4px;font-size:var(--fs-meta);color:var(--accent);border:1px solid currentColor;border-radius:var(--r-sm);padding:0 6px}
  tr.used > *{background:color-mix(in srgb,var(--accent) 6%,var(--panel))}
</style>
