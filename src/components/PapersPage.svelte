<!--
  論文導讀（?page=papers）：閱讀路線、依主題的重點論文、研究中的方法。
  ?paper=<arXiv id> 是一篇論文的筆記；?term=<id> 是一個研究中的方法（沿用術語卡片）。資料在 lib/papers.js。
-->
<script>
  import { app, openPapers, openGlossary, openTerm, openTrends, backToToc } from "../lib/app.svelte.js";
  import { PAPERS, PAPER_BY_ID, TOPICS, PATHS, METHODS, isResearch, papersOf, paperUrl, TERM_BY_ID } from "../lib/papers.js";
  import { TRENDS } from "../lib/trends.js";
  import { SECTIONS, groupsOf, shortName, searchGlossary } from "../lib/glossaryNav.js";
  import TermCard from "./TermCard.svelte";
  import MathText from "./MathText.svelte";

  let q = $state(""), top = $state();
  const paper = $derived(app.gSel.paper ? PAPER_BY_ID.get(app.gSel.paper) : null);
  const term = $derived(app.gSel.term && isResearch(app.gSel.term) ? TERM_BY_ID.get(app.gSel.term) : null);
  const has = $derived(!!(app.gSel.paper || app.gSel.term));

  const words = $derived(q.trim().toLowerCase().split(/\s+/).filter(Boolean));
  const hit = p => { const s = [p.name, p.title, p.author, p.id, p.date, p.one, p.problem, p.idea, ...p.terms.map(t => TERM_BY_ID.get(t).name)].join(" ").toLowerCase(); return words.every(w => s.includes(w)); };
  const papers = $derived(words.length ? PAPERS.filter(hit) : PAPERS);
  const methods = $derived(words.length ? searchGlossary(q, METHODS).filter(r => r.kind === "term").map(r => r.item) : METHODS);
  const topics = $derived(TOPICS.map(t => ({ ...t, list: papers.filter(p => p.topic === t.id).sort((a, b) => a.date.localeCompare(b.date)) })).filter(t => t.list.length));
  const cats = $derived(SECTIONS.flatMap(s => s.cats).map(c => [c, groupsOf(c, methods).flatMap(([, l]) => l)]).filter(([, l]) => l.length));

  // 論文頁：同主題的上一篇 / 下一篇，和所在的閱讀路線
  const mates = $derived(paper ? PAPERS.filter(p => p.topic === paper.topic).sort((a, b) => a.date.localeCompare(b.date)) : []);
  const at = $derived(paper ? mates.indexOf(paper) : -1);
  const routes = $derived(paper ? PATHS.filter(r => r.papers.includes(paper.id)) : []);
  const inTrends = $derived(paper ? TRENDS.filter(t => t.papers.includes(paper.id)) : term ? TRENDS.filter(t => t.terms.includes(term.id)) : []);
  const refs = $derived(term ? papersOf(term) : []);

  $effect(() => { app.gSel; if (has && top && top.getBoundingClientRect().top < 0) top.scrollIntoView({ block: "start" }); });
  const go = id => document.getElementById(id)?.scrollIntoView({ block: "start" });
  const by = p => p.authors > 1 ? `${p.author} 等 ${p.authors} 人` : p.author;
  const ym = d => d.slice(0, 7);
</script>

{#snippet trendLinks()}
  {#if inTrends.length}
    <div class="more"><span>相關趨勢：</span>{#each inTrends as t}<button type="button" class="btn sm" onclick={() => openTrends({ trend: t.id })}>{t.title}</button>{/each}</div>
  {/if}
{/snippet}

<main class="pp" bind:this={top}>
  {#if has}<button type="button" class="btn sm back" onclick={backToToc}>← 論文導讀</button>{/if}

  {#if paper}
    <article class="card pnote">
      <header>
        <div class="crumb">{TOPICS.find(t => t.id === paper.topic).title}</div>
        <h1>{paper.name}</h1>
        <p class="one">{paper.one}</p>
        <p class="ref"><a href={paperUrl(paper.id)} target="_blank" rel="noopener noreferrer"><MathText text={paper.title} /></a><span>{by(paper)}，{ym(paper.date)}，arXiv:{paper.id}</span></p>
      </header>
      <section><h2>問題</h2><p>{paper.problem}</p></section>
      <section><h2>做法</h2><p>{paper.idea}</p></section>
      <section><h2>結果與影響</h2><p>{paper.result}</p></section>
      {#if paper.terms.length}
        <section>
          <h2>讀之前先懂這些</h2>
          <ul class="terms">
            {#each paper.terms.map(t => TERM_BY_ID.get(t)) as t}<li><button type="button" class="lk" onclick={() => openTerm(t.id)}>{shortName(t)}</button><span><MathText text={t.summary} /></span></li>{/each}
          </ul>
        </section>
      {/if}
    </article>
    {#each routes as r}
      <nav class="route" aria-label="閱讀路線：{r.title}">
        <b>{r.title}</b>
        <ol>{#each r.papers.map(i => PAPER_BY_ID.get(i)) as p}<li><button type="button" class="lk" aria-current={p === paper ? "page" : undefined} onclick={() => openPapers({ paper: p.id })}>{p.name}</button></li>{/each}</ol>
      </nav>
    {/each}
    {@render trendLinks()}
    <div class="pn">
      {#if at > 0}<button type="button" class="btn sm" onclick={() => openPapers({ paper: mates[at - 1].id })}>← {mates[at - 1].name}</button>{:else}<span></span>{/if}
      {#if at < mates.length - 1}<button type="button" class="btn sm" onclick={() => openPapers({ paper: mates[at + 1].id })}>{mates[at + 1].name} →</button>{/if}
    </div>
  {:else if term}
    <div class="crumb">研究中的方法　{term.cat}</div>
    {#key term.id}<div class="card"><TermCard {term} headingLevel={1} showCat={false} /></div>{/key}
    {#if refs.length}
      <section class="refs">
        <h2>論文</h2>
        <ul>{#each refs as p}<li><a href={paperUrl(p.id)} target="_blank" rel="noopener noreferrer"><MathText text={p.title} /></a><span>{by(p)}，{ym(p.date)}</span></li>{/each}</ul>
      </section>
    {/if}
    {@render trendLinks()}
  {:else if has}
    <p class="empty">找不到這篇論文或方法，可能已經改名或移到術語百科。{#if app.gSel.term}<button type="button" class="lk" onclick={() => openGlossary({ term: app.gSel.term })}>到術語百科找找看</button>{/if}</p>
  {:else}
    <header class="intro">
      <h1>論文導讀</h1>
      <p>{PAPERS.length} 篇重點論文的筆記，說明原本的問題、做法和結果。後面另外整理 {METHODS.length} 個還在研究階段的方法，普及之後會移到術語百科。</p>
      <input class="input" type="search" bind:value={q} placeholder="搜尋論文、作者、年份或方法" aria-label="搜尋論文和方法" />
    </header>

    {#if !words.length}
      <section aria-labelledby="pp-paths">
        <h2 id="pp-paths">閱讀路線</h2>
        <div class="paths">
          {#each PATHS as r}
            <div class="path">
              <h3>{r.title}</h3>
              <p>{r.desc}</p>
              <ol>{#each r.papers.map(i => PAPER_BY_ID.get(i)) as p}<li><button type="button" class="lk" onclick={() => openPapers({ paper: p.id })}>{p.name}</button></li>{/each}</ol>
            </div>
          {/each}
        </div>
      </section>
      <nav class="jump" aria-label="跳到主題">
        {#each topics as t}<button type="button" class="lk" onclick={() => go("t-" + t.id)}>{t.title}</button>{/each}
        <button type="button" class="lk" onclick={() => go("t-methods")}>研究中的方法</button>
      </nav>
    {/if}

    {#each topics as t (t.id)}
      <section id="t-{t.id}">
        <h2>{t.title}<span>{t.desc}</span></h2>
        <ul class="rows">
          {#each t.list as p (p.id)}
            <li><button type="button" onclick={() => openPapers({ paper: p.id })}><span class="yr">{p.date.slice(0, 4)}</span><b>{p.name}</b><span class="d">{p.one}</span></button></li>
          {/each}
        </ul>
      </section>
    {/each}

    {#if methods.length}
      <section id="t-methods">
        <h2>研究中的方法<span>多半只有少數論文提出，還沒有普遍使用</span></h2>
        {#each cats as [c, l] (c)}
          <h3 class="cat">{c}</h3>
          <ul class="rows">
            {#each l as m (m.id)}
              <li><button type="button" onclick={() => openPapers({ term: m.id })}><span class="yr">{papersOf(m)[0]?.date.slice(0, 4) ?? ""}</span><b>{shortName(m)}</b><span class="d"><MathText text={m.summary} /></span></button></li>
            {/each}
          </ul>
        {/each}
      </section>
    {/if}
    {#if !papers.length && !methods.length}<p class="empty">沒有符合「{q}」的論文或方法。已經普及的技術在<button type="button" class="lk" onclick={() => { app.gq = q; openGlossary({}); }}>術語百科</button>。</p>{/if}
  {/if}
</main>

<style>
  .pp{display:flex;flex-direction:column;gap:28px;max-width:1000px;min-width:0;padding-bottom:40px;scroll-margin-top:12px}
  h1{white-space:normal;margin:0;font-size:1.5rem;font-weight:600}
  h2{margin:0 0 8px;font-size:var(--fs-title);font-weight:600;display:flex;flex-wrap:wrap;align-items:baseline;gap:4px 10px}
  h2 span{font-size:var(--fs-label);color:var(--muted);font-weight:400}
  h3{margin:0;font-size:var(--fs-ui);font-weight:600}
  section{scroll-margin-top:12px;min-width:0}
  .intro{display:flex;flex-direction:column;gap:8px}
  .intro p{margin:0;color:var(--muted);line-height:1.7;max-width:46em}
  .intro .input{width:100%;max-width:420px}
  .lk{all:unset;cursor:pointer;text-decoration:underline;text-decoration-color:var(--edge);text-underline-offset:3px}
  .lk:hover{text-decoration-color:currentColor}
  .lk:focus-visible,.rows button:focus-visible{outline:2px solid var(--accent);outline-offset:2px;border-radius:var(--r-sm)}
  .lk[aria-current]{font-weight:600;text-decoration:none}

  .paths{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,210px),1fr));gap:20px 28px}
  .path p{margin:2px 0 8px;color:var(--muted);font-size:var(--fs-label);line-height:1.6}
  .path ol{margin:0;padding-left:1.4em;display:flex;flex-direction:column;gap:5px;font-size:var(--fs-ui)}
  .path li::marker{color:var(--muted);font-variant-numeric:tabular-nums}
  .jump{display:flex;flex-wrap:wrap;gap:8px 18px;font-size:var(--fs-label);border-block:1px solid var(--line);padding:10px 0}

  .rows{list-style:none;margin:0;padding:0;border-top:1px solid var(--line)}
  .rows li{border-bottom:1px solid var(--line)}
  .rows button{all:unset;box-sizing:border-box;cursor:pointer;width:100%;display:grid;grid-template-columns:3em minmax(9em,15em) minmax(0,1fr);gap:4px 14px;padding:9px 4px;align-items:baseline;font-size:var(--fs-ui)}
  .rows button:hover{background:var(--sh-bg)}
  .yr{color:var(--muted);font-size:var(--fs-label);font-variant-numeric:tabular-nums}
  .rows b{font-weight:500;overflow-wrap:anywhere}
  .d{color:var(--muted);line-height:1.6}
  .cat{margin:18px 0 6px;color:var(--muted);font-weight:500}

  .back{align-self:flex-start;margin-bottom:-14px}
  .crumb{color:var(--muted);font-size:var(--fs-label)}
  .pp > .crumb{margin-bottom:-18px}
  .card{border:1px solid var(--line);background:var(--panel);border-radius:var(--r-lg);padding:18px 22px;min-width:0}
  .card :global(h1){white-space:normal;font-size:1.35rem}
  .card :global(.figs){display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));gap:10px;align-items:start}
  .card :global(.figs figure){max-width:520px}
  .pnote{display:flex;flex-direction:column;gap:18px}
  .pnote header{display:flex;flex-direction:column;gap:6px}
  .pnote .one{margin:0;font-size:var(--fs-body);line-height:1.6}
  .pnote section p{margin:0;line-height:1.8;max-width:44em}
  .pnote h2{margin-bottom:4px;font-size:var(--fs-ui)}
  .ref{margin:4px 0 0;display:flex;flex-direction:column;gap:2px;font-size:var(--fs-label);line-height:1.6}
  .ref span,.refs span{color:var(--muted)}
  .ref a,.refs a{color:inherit;text-underline-offset:3px}
  .terms{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:6px;font-size:var(--fs-ui)}
  .terms li{display:grid;grid-template-columns:minmax(7em,12em) minmax(0,1fr);gap:2px 14px;line-height:1.6}
  .terms .lk{justify-self:start;font-weight:500}
  .terms span{color:var(--muted)}
  .refs ul{margin:0;padding:0;list-style:none;display:flex;flex-direction:column;gap:8px;font-size:var(--fs-ui)}
  .refs li{display:flex;flex-direction:column;gap:1px}
  .refs span{font-size:var(--fs-label)}
  .route{font-size:var(--fs-label);display:flex;flex-wrap:wrap;gap:6px 14px;align-items:baseline}
  .route ol{list-style:none;margin:0;padding:0;display:flex;flex-wrap:wrap;gap:6px}
  .route li:not(:last-child)::after{content:"→";color:var(--muted);margin-left:6px}
  .more{display:flex;flex-wrap:wrap;align-items:center;gap:6px;font-size:var(--fs-label);color:var(--muted)}
  .pn{display:flex;justify-content:space-between;gap:8px}
  .empty{color:var(--muted);line-height:1.7}
  .empty .lk{color:var(--fg)}
  @media (max-width:620px){
    .rows button{grid-template-columns:3em minmax(0,1fr)}
    .d{grid-column:2}
    .terms li{grid-template-columns:minmax(0,1fr)}
    .card{padding:14px}
  }
  @media (pointer:coarse){ .path ol{gap:12px} .jump{gap:14px 20px} }
</style>
