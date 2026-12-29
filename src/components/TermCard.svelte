<!--
  術語卡片：popover、drawer、術語百科共用。
  variant = "brief"（popover：一句話 + 這個模型的幾個數字）或 "full"（全部內容 + 圖解）
-->
<script module>
  const nameOf = new Map(index.terms.map(t => [t.id, t.name]));
</script>

<script>
  import { app, focusGraph, canFind, openTerm } from "../lib/app.svelte.js";
  import index from "../lib/glossaryIndex.js?computed";
  import { pages, preload } from "../lib/pages.svelte.js";
  import Formula from "./Formula.svelte";
  import MathText from "./MathText.svelte";
  import Diagram from "./diagrams/Diagram.svelte";

  let { term, variant = "full", headingLevel = 3, showCat = true } = $props();
  // 「這個模型」的數值和「在圖上看」要用術語的函式，有載入模型時才需要
  const full = $derived(pages.views.full), live = $derived(full?.TERM_BY_ID.get(term.id));
  $effect(() => { if (app.spec) preload("full"); });
  const params = $derived(live ? full.termParams(live, app.spec, app.graph, app.pOf) : null);
  const findable = $derived(params && canFind(live.find, !!live.vision));
  const related = $derived((term.related || []).filter(id => nameOf.has(id)));
</script>

<article class="tc {variant}">
  <header>
    <svelte:element this={"h" + headingLevel} class="name">{term.name}</svelte:element>
    {#if term.abbr}<span class="abbr">{term.abbr}</span>{/if}
    {#if variant === "full" && showCat}<span class="cat">{term.cat}</span>{/if}
  </header>
  <p class="summary"><MathText text={term.summary} /></p>

  {#if variant === "full"}
    {#if term.plain}
      <p class="plain"><MathText text={term.plain} /></p>
    {/if}
    {#if term.diagram}<div class="figs">{#each [term.diagram].flat() as d (d)}<Diagram name={d} />{/each}</div>{/if}
    <section class="part">
      <h4>做法</h4>
      {#each term.what.split(/\n{2,}/) as para}<p><MathText text={para} /></p>{/each}
    </section>
    <Formula lines={term.formula} />
    {#if term.traits?.length}
      <section class="part">
        <h4>做法的特點</h4>
        <ul class="traits">
          {#each term.traits as x}
            {@const m = x.match(/^([^：$]{1,14})：(.*)$/s)}
            <li>{#if m}<b>{m[1]}</b>　<MathText text={m[2]} />{:else}<MathText text={x} />{/if}</li>
          {/each}
        </ul>
      </section>
    {/if}
  {/if}


{#snippet modelBlock()}
  {#if params && params.length}
    <section class="model">
      <h4>這個模型 <span class="mono">{app.id}</span></h4>
      <dl>
        {#each (variant === "brief" ? params.slice(0, 4) : params) as [k, v]}<dt>{k}</dt><dd>{v}</dd>{/each}
      </dl>
    </section>
  {/if}
{/snippet}
  {#if variant === "brief"}{@render modelBlock()}{/if}

  {#if variant === "full"}
    {#if term.tradeoff}
      <section class="part to">
        <h4>優缺點{#if term.tradeoff.vs}<span class="vs">（相對於 {term.tradeoff.vs}）</span>{/if}</h4>
        <div class="pc">
          <div class="pro"><b>優點</b><ul>{#each term.tradeoff.pros as x}<li><MathText text={x} /></li>{/each}</ul></div>
          <div class="con"><b>缺點</b><ul>{#each term.tradeoff.cons as x}<li><MathText text={x} /></li>{/each}</ul></div>
        </div>
      </section>
    {/if}
    {#if term.uses?.length}
      <section class="part">
        <h4>用在哪裡</h4>
        <ul>{#each term.uses as u}<li><MathText text={u} /></li>{/each}</ul>
      </section>
    {/if}
    {@render modelBlock()}
    {#if term.notes?.length}
      <section class="part">
        <h4>補充</h4>
        <ul>{#each term.notes as n}<li><MathText text={n} /></li>{/each}</ul>
      </section>
    {/if}
    {#if term.source || term.sources}
      <div class="rel">
        {#each term.sources || [["原始資料", term.source]] as [label, url], i}
          {#if i}、{/if}<a class="link" href={url} target="_blank" rel="noopener noreferrer">{label}</a>
        {/each}
      </div>
    {/if}
    {#if related.length || findable}
      <footer>
        {#if findable}<button class="btn sm" type="button" onclick={() => focusGraph(live.find, !!live.vision)}>在圖上看</button>{/if}
        {#if related.length}
          <span class="rel">相關：{#each related as id, i}<button type="button" class="link" onclick={() => openTerm(id)}>{nameOf.get(id)}</button>{#if i < related.length - 1}、{/if}{/each}</span>
        {/if}
      </footer>
    {/if}
  {:else}
    <p class="hint">點一下看完整說明</p>
  {/if}
</article>

<style>
  .figs{display:flex;flex-direction:column;gap:10px}
  .tc{display:flex;flex-direction:column;gap:8px;font-size:var(--fs-ui);min-width:0}
  header{display:flex;flex-wrap:wrap;gap:4px 8px;align-items:baseline}
  .name{margin:0;font-size:var(--fs-body);font-weight:500}
  .brief .name{font-size:var(--fs-body)}
  .abbr{font-family:var(--font-mono);font-size:var(--fs-label);color:var(--muted)}
  .cat{margin-left:auto;font-size:var(--fs-meta);color:var(--muted)}
  p{margin:0}
  .summary{font-weight:500}
  .full .summary{color:var(--muted);font-weight:400}
  h4{margin:4px 0 0;font-size:var(--fs-ui);color:var(--fg);font-weight:500}
  /* 完整卡片的段落（做法、優缺點、用在哪裡、補充）：細線分開，段落標題用小一級的灰色標籤，和內文分得出來 */
  .part{border-top:1px solid var(--line);padding-top:10px;margin-top:4px;gap:6px}
  .part > h4{margin:0;font-size:var(--fs-label);color:var(--muted);font-weight:500;line-height:1.4}
  .part .vs{font-weight:400}
  h4 .mono{font-weight:400;overflow-wrap:anywhere}
  .model{background:var(--bg);border:1px solid var(--line);border-radius:var(--r);padding:8px 12px;display:flex;flex-direction:column;gap:4px}
  dl{margin:0;display:grid;grid-template-columns:fit-content(48%) minmax(0,1fr);gap:2px 10px}
  dt{color:var(--muted)}
  dd{margin:0;font-family:var(--font-mono);font-size:var(--fs-label);overflow-wrap:anywhere}
  ul{margin:0;padding-left:18px;display:flex;flex-direction:column;gap:3px}
  .to{display:flex;flex-direction:column;gap:4px}
  .vs{font-weight:400}
  .pc{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:8px}
  .pc>div{display:flex;flex-direction:column;gap:4px;min-width:0;padding-left:10px;border-left:2px solid var(--line)}
  .pc>.pro{border-left-color:color-mix(in srgb,var(--ok) 55%,var(--line))}
  .pc>.con{border-left-color:color-mix(in srgb,var(--err) 50%,var(--line))}
  .pc b{font-size:var(--fs-label);font-weight:500;color:var(--fg)}
  footer{display:flex;flex-wrap:wrap;gap:8px 12px;align-items:center;padding-top:2px}
  .rel{color:var(--muted);font-size:var(--fs-label)}
  .link{all:unset;cursor:pointer;color:var(--fg);text-decoration:underline;text-decoration-color:var(--line);text-underline-offset:3px}
  .link:hover{text-decoration-color:currentColor}
  .link:focus-visible{outline:2px solid var(--accent)}
  .hint{font-size:var(--fs-label);color:var(--muted)}
  section{display:flex;flex-direction:column;gap:4px}
  .plain{line-height:1.75;font-size:var(--fs-ui)}
  .traits{gap:6px}
  .traits b{font-weight:500;color:var(--fg)}
</style>
