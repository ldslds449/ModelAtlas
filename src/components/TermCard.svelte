<!--
  術語卡片：popover、drawer、術語總覽共用。
  variant = "brief"（popover：一句話 + 這個模型的幾個數字）或 "full"（全部內容 + 圖解）
-->
<script>
  import { app, focusGraph, canFind, openTerm } from "../lib/app.svelte.js";
  import { termParams, TERM_BY_ID } from "../lib/glossary.js";
  import Formula from "./Formula.svelte";
  import Diagram from "./diagrams/Diagram.svelte";

  let { term, variant = "full", headingLevel = 3 } = $props();
  const params = $derived(termParams(term, app.spec, app.graph, app.pOf));
  const findable = $derived(params && canFind(term.find, !!term.vision));
  const related = $derived((term.related || []).map(id => TERM_BY_ID.get(id)).filter(Boolean));
</script>

<article class="tc {variant}">
  <header>
    <svelte:element this={"h" + headingLevel} class="name">{term.name}</svelte:element>
    {#if term.abbr}<span class="abbr">{term.abbr}</span>{/if}
    {#if variant === "full"}<span class="cat">{term.cat}</span>{/if}
  </header>
  <p class="summary">{term.summary}</p>

  {#if variant === "full"}
    {#if term.diagram}<Diagram name={term.diagram} />{/if}
    <p>{term.what}</p>
    <Formula lines={term.formula} />
  {/if}

  {#if params && params.length}
    <section class="model">
      <h4>這個模型 <span class="mono">{app.id}</span></h4>
      <dl>
        {#each (variant === "brief" ? params.slice(0, 4) : params) as [k, v]}<dt>{k}</dt><dd>{v}</dd>{/each}
      </dl>
    </section>
  {/if}

  {#if variant === "full"}
    {#if term.tradeoff}
      <section class="to">
        <h4>優缺點{#if term.tradeoff.vs}<span class="vs">（相對於 {term.tradeoff.vs}）</span>{/if}</h4>
        <div class="pc">
          <div class="pro"><b>優點</b><ul>{#each term.tradeoff.pros as x}<li>{x}</li>{/each}</ul></div>
          <div class="con"><b>缺點</b><ul>{#each term.tradeoff.cons as x}<li>{x}</li>{/each}</ul></div>
        </div>
      </section>
    {/if}
    {#if term.notes?.length}
      <h4>補充</h4>
      <ul>{#each term.notes as n}<li>{n}</li>{/each}</ul>
    {/if}
    {#if related.length || findable}
      <footer>
        {#if findable}<button class="btn sm" type="button" onclick={() => focusGraph(term.find, !!term.vision)}>在圖上看</button>{/if}
        {#if related.length}
          <span class="rel">相關：{#each related as r, i}<button type="button" class="link" onclick={() => openTerm(r.id)}>{r.name}</button>{#if i < related.length - 1}、{/if}{/each}</span>
        {/if}
      </footer>
    {/if}
  {:else}
    <p class="hint">點一下看完整說明{term.diagram ? "和圖解" : ""}</p>
  {/if}
</article>

<style>
  .tc{display:flex;flex-direction:column;gap:8px;font-size:.84rem;min-width:0}
  header{display:flex;flex-wrap:wrap;gap:4px 8px;align-items:baseline}
  .name{margin:0;font-size:1rem;font-weight:600}
  .brief .name{font-size:.92rem}
  .abbr{font-family:var(--font-mono);font-size:.72rem;color:var(--muted);border:1px solid var(--line);border-radius:4px;padding:0 5px}
  .cat{margin-left:auto;font-size:.72rem;color:var(--muted)}
  p{margin:0}
  .summary{font-weight:500}
  .full .summary{color:var(--muted);font-weight:400}
  h4{margin:2px 0 0;font-size:.74rem;color:var(--muted);font-weight:600}
  h4 .mono{font-weight:400;overflow-wrap:anywhere}
  .model{background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:6px 9px;display:flex;flex-direction:column;gap:4px}
  dl{margin:0;display:grid;grid-template-columns:fit-content(48%) minmax(0,1fr);gap:2px 10px}
  dt{color:var(--muted)}
  dd{margin:0;font-family:var(--font-mono);font-size:.76rem;overflow-wrap:anywhere}
  ul{margin:0;padding-left:18px;display:flex;flex-direction:column;gap:3px}
  .to{display:flex;flex-direction:column;gap:4px}
  .vs{font-weight:400}
  .pc{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:8px}
  .pc>div{border:1px solid var(--line);border-left:3px solid var(--c);border-radius:6px;padding:6px 9px;display:flex;flex-direction:column;gap:3px;min-width:0}
  .pc b{font-size:.74rem;color:var(--c)}
  .pro{--c:var(--norm)} .con{--c:var(--rope)}
  footer{display:flex;flex-wrap:wrap;gap:8px 12px;align-items:center;padding-top:2px}
  .rel{color:var(--muted);font-size:.8rem}
  .link{all:unset;cursor:pointer;color:var(--accent)}
  .link:hover{text-decoration:underline}
  .link:focus-visible{outline:2px solid var(--accent)}
  .hint{font-size:.74rem;color:var(--muted)}
</style>
