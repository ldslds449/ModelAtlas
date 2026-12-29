<!-- 比較表的演進（lib/evolution.js）：依時間排的時間軸，每一步「遇到什麼問題 → 誕生什麼」，目前主流的標出來 -->
<script>
  import { openGlossary } from "../lib/app.svelte.js";
  import index from "../lib/glossaryIndex.js?computed";
  import { shortName } from "../lib/glossarySections.js";
  import MathText from "./MathText.svelte";

  const TERM_BY_ID = new Map(index.terms.map(t => [t.id, t]));
  let { evo, headingLevel = 3 } = $props();
  const steps = $derived(evo.steps.map(st => {
    const t = st.term ? TERM_BY_ID.get(st.term) : null;
    const i = st.why.indexOf("→");
    return { ...st, t, label: st.name ?? (t ? shortName(t) : ""),
      problem: i > 0 ? st.why.slice(0, i).trim() : "", answer: i > 0 ? st.why.slice(i + 1).trim() : st.why };
  }));
</script>

<section class="evo">
  <svelte:element this={"h" + headingLevel} class="h">演進：因為什麼問題，誕生了什麼</svelte:element>
  <ol>
    {#each steps as st}
      <li class:main={st.main}>
        <span class="year">{st.year}</span>
        <span class="dot" aria-hidden="true"></span>
        <div class="body">
          <div class="name">
            {#if st.t}<button type="button" class="link" onclick={() => openGlossary({ term: st.t.id })}>{st.label}</button>{:else}<span>{st.label}</span>{/if}
            {#if st.main}<span class="badge">目前主流</span>{/if}
          </div>
          {#if st.problem}
            <p class="why"><span class="k">問題</span><MathText text={st.problem} /></p>
            <p class="ans"><span class="k">做法</span><MathText text={st.answer} /></p>
          {:else}
            <p class="ans"><MathText text={st.answer} /></p>
          {/if}
        </div>
      </li>
    {/each}
  </ol>
  {#if evo.now}<p class="now"><b>目前主流</b><MathText text={evo.now} /></p>{/if}
</section>

<style>
  .evo{display:flex;flex-direction:column;gap:10px;min-width:0}
  .h{margin:0;font-size:var(--fs-body);font-weight:500}
  ol{list-style:none;margin:0;padding:0;display:flex;flex-direction:column}
  /* 左欄年份、中間一條直線和圓點、右邊內容 */
  li{display:grid;grid-template-columns:5.6em 14px minmax(0,1fr);column-gap:10px;position:relative;padding-bottom:14px}
  li:last-child{padding-bottom:0}
  li::before{content:"";position:absolute;left:calc(5.6em + 10px + 6px);top:14px;bottom:-2px;width:2px;background:var(--line)}
  li:last-child::before{display:none}
  .year{font-family:var(--font-mono);font-size:var(--fs-label);color:var(--muted);text-align:right;padding-top:2px;font-variant-numeric:tabular-nums;white-space:nowrap}
  .dot{width:10px;height:10px;margin:5px 0 0 1px;border-radius:50%;background:var(--bg);border:2px solid var(--edge);box-sizing:border-box;position:relative;z-index:1}
  li.main .dot{background:var(--accent);border-color:var(--accent)}
  .body{display:flex;flex-direction:column;gap:3px;min-width:0}
  .name{display:flex;flex-wrap:wrap;align-items:baseline;gap:4px 8px;font-weight:500}
  .link{all:unset;cursor:pointer;color:var(--fg);text-decoration:underline;text-decoration-color:var(--line);text-underline-offset:3px}
  .link:hover{text-decoration-color:currentColor}
  .link:focus-visible{outline:2px solid var(--accent);border-radius:var(--r-xs)}
  .badge{font-size:var(--fs-meta);font-weight:400;color:var(--accent);border:1px solid currentColor;border-radius:var(--r-sm);padding:0 6px}
  p{margin:0;line-height:1.6;font-size:var(--fs-label)}
  .why{color:var(--muted)}
  .k{display:inline-block;min-width:2.6em;margin-right:6px;font-size:var(--fs-meta);color:var(--muted);font-weight:500}
  .now{padding:8px 12px;border-radius:var(--r);background:color-mix(in srgb,var(--accent) 7%,var(--panel));border:1px solid color-mix(in srgb,var(--accent) 25%,var(--line))}
  .now b{font-weight:500;margin-right:8px;color:var(--accent)}
  @media (max-width:560px){
    li{grid-template-columns:14px minmax(0,1fr)}
    li::before{left:6px}
    .year{grid-column:2;grid-row:1;text-align:left;padding:0}
    .dot{grid-column:1;grid-row:1}
    .body{grid-column:2}
  }
</style>
