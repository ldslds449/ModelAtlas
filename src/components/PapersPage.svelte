<!--
  論文庫（?page=papers）：把論文整理成主題 → 分支，論文直接連到 arXiv。
    整理（預設）：全部主題的心智圖；topic=<id> 是一個主題的心智圖和分類。
    清單：搜尋、標籤、篩選、排序、匯出。研究中的方法：RESEARCH 列出的術語，?term=<id> 是其中一個。
  分類在 lib/paperMap.js，標籤在 lib/paperTags.js，論文在 lib/papers.js；網頁上用的是打包時算好的 paperOverview.js 和 paperStore.js。檢視狀態在 app.lib（寫進網址）。
-->
<script>
  import { tick } from "svelte";
  import { app, openPapers, openGlossary, openTerm, openTrends, backToToc, writeLibUrl } from "../lib/app.svelte.js";
  import { isResearch, paperUrl } from "../lib/research.js";
  import overviewData from "../lib/paperOverview.js?computed";
  import { pages, loadPage, preload } from "../lib/pages.svelte.js";
  import PageLoading from "./PageLoading.svelte";
  import MindMap from "./MindMap.svelte";

  const { topics: TOPICS, tagGroups: TAG_GROUPS, tagCount: allTags, trends: TRENDS, total } = overviewData;
  const TAG_BY_ID = new Map(TAG_GROUPS.flatMap(g => g.tags).map(t => [t.id, t]));
  // 論文在背景下載（paperStore.js）；全部主題的心智圖不用等它
  const lib = $derived(pages.views.library);
  const LIBRARY = $derived(lib?.LIBRARY ?? []);
  preload("library");

  let top = $state(), said = $state("");
  let tagsOpen = $state(innerWidth > 620);
  const topicOf = id => TOPICS.find(t => t.id === id);
  const year = p => p.date.slice(0, 4), ym = p => p.date.slice(0, 7);
  // 沒有一句話定位的論文顯示原標題，去掉和名稱重複的部分
  const rest = p => p.title === p.name ? "" : p.title.startsWith(p.name + ":") ? p.title.slice(p.name.length + 1).trim() : p.title;
  const size = t => t.branches.reduce((n, b) => n + b.n, 0);
  const YEARS = $derived([...new Set(LIBRARY.map(year))]);   // 新的在前

  // 舊網址的 ?paper=<id>：打開它所屬的主題，並標出那一篇
  const mark = $derived(lib?.LIB_BY_ID.get(app.gSel.paper));
  const method = $derived(isResearch(app.gSel.term) ? app.gSel.term : "");
  const view = $derived(mark ? "map" : app.lib.view);
  // 只有「研究中的方法」要用術語卡片和數學式，打開時才載入
  const parts = $derived(pages.views.methods);
  $effect(() => { if (method || view === "methods") preload("methods"); });
  const term = $derived(method ? parts?.TERM_BY_ID.get(method) : null);
  /** 這個畫面還缺哪一份資料（空字串是都有了） */
  const waiting = $derived((method || view === "methods") && !parts ? "methods" : !lib && (method || view !== "map" || app.lib.topic || app.gSel.paper) ? "library" : "");
  const topic = $derived(view === "map" ? topicOf(mark ? mark.topic : app.lib.topic) : null);
  const ti = $derived(TOPICS.indexOf(topic));
  const show = (set, keep = true) => openPapers({}, { ...(keep ? app.lib : {}), ...set });

  /* ---- 整理 ---- */
  async function goTopic(id, branch = null) {
    show({ view: "map", topic: id });
    try { await loadPage("library"); } catch (_) { return; }   // 畫面會顯示「讀取失敗」
    await tick();
    const el = branch == null ? top : document.getElementById("br-" + branch);
    if (branch != null || el.getBoundingClientRect().top < 0) el?.scrollIntoView({ block: "start" });
  }
  const overview = TOPICS.map(t => ({ label: t.title, color: t.color, onclick: () => goTopic(t.id), children: t.branches.map((b, i) => ({ label: b.title, n: b.n, title: b.desc, strong: true, onclick: () => goTopic(t.id, i) })) }));
  const topicMap = $derived(topic && lib ? topic.branches.map((b, i) => ({ label: b.title, color: topic.color, title: b.desc, onclick: () => document.getElementById("br-" + i)?.scrollIntoView({ block: "start" }),
    children: lib.papersIn(topic, b).map(p => ({ label: p.name, n: year(p), href: paperUrl(p.id), title: p.title, strong: p.key })) })) : []);
  const termsOf = b => [...new Set(lib.papersIn(topic, b).flatMap(p => p.refs))].slice(0, 6).map(id => lib.TERM.get(id));
  const inTrends = $derived(topic && lib ? TRENDS.filter(t => t.papers.some(id => lib.LIB_BY_ID.get(id)?.topic === topic.id)) : term ? TRENDS.filter(t => t.terms.includes(term.id)) : []);
  const refs = $derived(term && lib ? lib.papersOf(term.id) : []);
  $effect(() => { if (mark) tick().then(() => document.getElementById("p-" + mark.id)?.scrollIntoView({ block: "center" })); });
  $effect(() => { if (term && top && top.getBoundingClientRect().top < 0) top.scrollIntoView({ block: "start" }); });

  /* ---- 清單：每個搜尋字都要出現；名稱和標題裡的排前面 ---- */
  const words = $derived(app.lib.q.trim().toLowerCase().split(/\s+/).filter(Boolean));
  function score(p) {
    const ix = lib.INDEX.get(p.id), phrase = words.join(" ");
    let s = ix[0].startsWith(phrase) ? 30 : ix[0].includes(phrase) ? 20 : 0;
    for (const w of words) {
      const i = ix.findIndex(t => t.includes(w));
      if (i < 0) return -1;
      // 以搜尋字開頭的單字（ring）比夾在單字中間的（scoring）優先
      const at = ix[i].indexOf(w); s += [9, 4][i] * (at && /[a-z0-9]/.test(ix[i][at - 1]) ? .5 : 1);
    }
    return s;
  }
  // 標籤可以選好幾個，要全部符合；旁邊的數字是「再加這個標籤」會剩幾篇
  const tags = $derived(app.lib.tag.split(",").filter(t => TAG_BY_ID.has(t)));
  const toggleTag = id => app.lib.tag = (tags.includes(id) ? tags.filter(t => t !== id) : [...tags, id]).join(",");
  const goTag = id => { show({ view: "list", tag: id }, false); tick().then(() => { if (top.getBoundingClientRect().top < 0) top.scrollIntoView({ block: "start" }); }); };
  const tagCount = l => { const n = {}; for (const p of l) for (const t of p.tags) n[t] = (n[t] || 0) + 1; return n; };
  const inFilter = (p, skipTopic = false) => (skipTopic || !app.lib.topic || p.topic === app.lib.topic) && (!app.lib.from || year(p) >= app.lib.from) && (!app.lib.to || year(p) <= app.lib.to) && (!app.lib.only || p.key) && tags.every(t => p.tags.includes(t));
  const matched = $derived(LIBRARY.filter(p => inFilter(p, true)).map(p => ({ p, s: words.length ? score(p) : 0 })).filter(r => r.s >= 0));
  const counts = $derived(Object.fromEntries(TOPICS.map(t => [t.id, matched.filter(r => r.p.topic === t.id).length])));
  const ranked = $derived(app.lib.sort === "rel" && words.length > 0);
  const rows = $derived.by(() => {
    const l = matched.filter(r => inFilter(r.p));   // LIBRARY 已經是新到舊
    if (app.lib.sort === "old") l.reverse();
    if (ranked) l.sort((a, b) => b.s - a.s);
    return l.map(r => r.p);
  });
  const rowTags = $derived(tagCount(rows));
  const groups = $derived.by(() => {
    if (ranked) return [["", rows]];
    if (app.lib.group === "topic") return TOPICS.map(t => [t.title, rows.filter(p => p.topic === t.id)]).filter(([, l]) => l.length);
    if (app.lib.group === "year") return [...new Set(rows.map(year))].map(y => [y, rows.filter(p => year(p) === y)]);
    return [["", rows]];
  });
  const methods = $derived(!parts ? [] : words.length ? parts.searchGlossary(app.lib.q, parts.METHODS).filter(r => r.kind === "term").map(r => r.item) : parts.METHODS);
  const cats = $derived((parts?.SECTIONS ?? []).flatMap(s => s.cats).map(c => [c, parts.groupsOf(c, methods).flatMap(([, l]) => l)]).filter(([, l]) => l.length));
  const dirty = $derived(!!(app.lib.q || app.lib.topic || app.lib.from || app.lib.to || app.lib.only || tags.length));
  const clear = () => Object.assign(app.lib, { q: "", topic: "", tag: "", from: "", to: "", only: "", sort: "new" });
  // 在「整理」輸入搜尋字會切到清單、找全部主題；開始搜尋時改用相關度排序，清空就回到新到舊
  function onSearch(e) {
    const had = !!app.lib.q.trim(), q = e.currentTarget.value;
    if (view === "map" && q.trim()) { show({ view: "list", q, sort: "rel" }, false); return; }
    app.lib.q = q;
    if (!had && q.trim() && app.lib.sort === "new") app.lib.sort = "rel";
    if (!q.trim() && app.lib.sort === "rel") app.lib.sort = "new";
  }
  $effect(() => { Object.values(app.lib); writeLibUrl(); });

  /* ---- 複製 ---- */
  let timer;
  async function copy(text, msg) {
    try { await navigator.clipboard.writeText(text); said = msg; } catch (_) { said = "瀏覽器不允許複製"; }
    clearTimeout(timer); timer = setTimeout(() => said = "", 2500);
  }
  const bib = l => l.map(p => lib.bibtex(p)).join("\n\n");
  const line = p => `- [${p.name}](${paperUrl(p.id)})（${year(p)}）${p.one ? "：" + p.one : ""}`;
  const mdTopic = t => `# ${t.title}\n\n${t.sum}\n\n` + t.branches.map(b => `## ${b.title}\n\n${b.desc}\n\n${lib.papersIn(t, b).map(line).join("\n")}`).join("\n\n");
</script>

{#snippet trendLinks()}
  {#if inTrends.length}
    <section><h2>相關趨勢</h2><p class="tl">{#each inTrends as t}<button type="button" class="lk" onclick={() => openTrends({ trend: t.id })}>{t.title}</button>{/each}</p></section>
  {/if}
{/snippet}
{#snippet tagPicker(count, on, pick)}
  <div class="tags">{#each TAG_GROUPS.map(g => ({ ...g, tags: g.tags.filter(t => count[t.id] || on?.includes(t.id)) })).filter(g => g.tags.length) as g}<div class="tg" role="group" aria-label="標籤：{g.title}"><span class="gl">{g.title}</span>{#each g.tags as t (t.id)}<button type="button" class="tag" aria-pressed={on ? on.includes(t.id) : undefined} onclick={() => pick(t.id)}>{t.name}<span>{count[t.id] || 0}</span></button>{/each}</div>{/each}</div>
{/snippet}
{#snippet row(p, tagged = false)}
  <li id="p-{p.id}" class:mark={p === mark}><a class="r" href={paperUrl(p.id)} target="_blank" rel="noopener noreferrer"><span class="yr">{ym(p)}</span><span class="nm" class:key={p.key}>{p.name}</span><span class="d">{p.one || rest(p)}</span></a>{#if tagged && p.tags.length}<p class="pt">{#each p.tags as t}<button type="button" aria-pressed={tags.includes(t)} onclick={() => toggleTag(t)}>{TAG_BY_ID.get(t).name}</button>{/each}</p>{/if}</li>
{/snippet}

<main class="pp" bind:this={top}>
  <div class="said" role="status">{#if said}<span>{said}</span>{/if}</div>
  {#if term && !waiting}
    <button type="button" class="btn sm back" onclick={backToToc}>← 論文庫</button>
    <div class="crumb">研究中的方法　{term.cat}</div>
    {#key term.id}<div class="card"><parts.TermCard {term} headingLevel={1} showCat={false} /></div>{/key}
    {#if refs.length}<section><h2>論文</h2><ul class="rows">{#each refs as p (p.id)}{@render row(p)}{/each}</ul></section>{/if}
    {@render trendLinks()}
  {:else if method && waiting}
    <PageLoading name={waiting} />
  {:else if app.gSel.term}
    <button type="button" class="btn sm back" onclick={backToToc}>← 論文庫</button>
    <p class="empty">找不到這個方法，可能已經改名或移到術語百科。<button type="button" class="lk" onclick={() => openGlossary({ term: app.gSel.term })}>到術語百科找找看</button></p>
  {:else}
    <header class="intro">
      <h1>論文庫</h1>
      <p>{total} 篇論文，整理成 {TOPICS.length} 個主題、{TOPICS.reduce((n, t) => n + t.branches.length, 0)} 個分支。點論文會直接打開 arXiv。</p>
    </header>
    <search class="bar">
      <div class="line">
        <input class="input q" type="search" value={app.lib.q} oninput={onSearch} placeholder="搜尋標題、第一作者、術語、標籤或 arXiv id" aria-label="搜尋論文" />
        <div class="seg" role="group" aria-label="檢視方式">
          <button type="button" aria-pressed={view === "map"} onclick={() => show({ view: "map" }, false)}>整理</button>
          <button type="button" aria-pressed={view === "list"} onclick={() => show({ view: "list" })}>清單</button>
          <button type="button" aria-pressed={view === "methods"} onclick={() => show({ view: "methods" })}>研究中的方法</button>
        </div>
      </div>
      {#if view === "list" && lib}
        <div class="line">
          <label>主題 <select class="input" bind:value={app.lib.topic}><option value="">全部（{matched.length}）</option>{#each TOPICS as t}<option value={t.id}>{t.title}（{counts[t.id]}）</option>{/each}</select></label>
          <label>年份 <select class="input" bind:value={app.lib.from} aria-label="從哪一年"><option value="">最早</option>{#each YEARS as y}<option>{y}</option>{/each}</select></label>
          <label>到 <select class="input" bind:value={app.lib.to} aria-label="到哪一年"><option value="">現在</option>{#each YEARS as y}<option>{y}</option>{/each}</select></label>
          <label>排序 <select class="input" bind:value={app.lib.sort}><option value="new">新到舊</option><option value="old">舊到新</option><option value="rel" disabled={!words.length}>相關度</option></select></label>
          <label>分組 <select class="input" bind:value={app.lib.group} disabled={ranked} title={ranked ? "依相關度排序時不分組" : undefined}><option value="year">年份</option><option value="topic">主題</option><option value="none">不分組</option></select></label>
          <label class="ck"><input type="checkbox" checked={!!app.lib.only} onchange={e => app.lib.only = e.currentTarget.checked ? "key" : ""} />只看重點論文（{LIBRARY.filter(p => p.key).length}）</label>
        </div>
        <details class="tagbox" bind:open={tagsOpen}>
          <summary>標籤{#if tags.length}：{tags.map(t => TAG_BY_ID.get(t).name).join(" ＋ ")}{/if}</summary>
          {@render tagPicker(rowTags, tags, toggleTag)}
        </details>
      {/if}
    </search>

    {#if waiting}
      <PageLoading name={waiting} />
    {:else if topic}
      <nav class="tabs" aria-label="主題">
        <button type="button" class="lk" onclick={() => goTopic("")}>全部主題</button>
        {#each TOPICS as t}<button type="button" class="lk" aria-current={t === topic ? "page" : undefined} onclick={() => goTopic(t.id)}>{t.title}</button>{/each}
      </nav>
      <header class="th">
        <div><h2 class="big">{topic.title}<span>{size(topic)} 篇</span></h2><p>{topic.sum}</p></div>
        <div class="acts">
          <button type="button" class="btn sm" onclick={() => copy(mdTopic(topic), "已複製這個主題的 Markdown 整理")}>複製 Markdown</button>
          <button type="button" class="btn sm" onclick={() => copy(bib(topic.branches.flatMap(b => lib.papersIn(topic, b))), `已複製 ${size(topic)} 篇的 BibTeX`)}>複製 BibTeX</button>
        </div>
      </header>
      <MindMap root={topic.title} nodes={topicMap} label="{topic.title}的心智圖" />
      <p class="legend"><b>深色</b>是重點論文，淺色是同一分支的其他論文。</p>
      {#each topic.branches as b, i (b.title)}
        <section id="br-{i}">
          <h3>{b.title}<span>{b.n}</span></h3>
          <p class="desc">{b.desc}</p>
          <ul class="rows">{#each lib.papersIn(topic, b) as p (p.id)}{@render row(p)}{/each}</ul>
          {#if termsOf(b).length}<p class="tm">相關術語：{#each termsOf(b) as t}<button type="button" class="lk" onclick={() => openTerm(t.id)}>{t.short}</button>{/each}</p>{/if}
        </section>
      {/each}
      {@render trendLinks()}
      <div class="pn">
        {#if ti > 0}<button type="button" class="btn sm" onclick={() => goTopic(TOPICS[ti - 1].id)}>← {TOPICS[ti - 1].title}</button>{:else}<span></span>{/if}
        {#if ti < TOPICS.length - 1}<button type="button" class="btn sm" onclick={() => goTopic(TOPICS[ti + 1].id)}>{TOPICS[ti + 1].title} →</button>{/if}
      </div>
    {:else if view === "map"}
      <MindMap root="LLM 論文" nodes={overview} label="全部主題的心智圖" />
      <section>
        <h2>用標籤找</h2>
        <p class="desc">標籤會跨主題。點了之後還可以再加其他標籤縮小範圍。</p>
        {@render tagPicker(allTags, null, goTag)}
      </section>
      <section>
        <h2>每個主題在解決什麼</h2>
        <ul class="topics">
          {#each TOPICS as t}<li><button type="button" onclick={() => goTopic(t.id)}><b>{t.title}</b><span class="yr">{size(t)} 篇</span><span class="d">{t.sum}</span></button></li>{/each}
        </ul>
      </section>
    {:else if view === "methods"}
      <p class="hint">{methods.length} 個方法，多半只有少數論文提出，還沒有普遍使用；普及之後會移到術語百科。</p>
      {#each cats as [c, l] (c)}
        <section>
          <h3>{c}<span>{l.length}</span></h3>
          <ul class="rows">
            {#each l as m (m.id)}
              <li><button type="button" class="r" onclick={() => openPapers({ term: m.id })}><span class="yr">{lib.papersOf(m.id)[0]?.date.slice(0, 7) ?? ""}</span><span class="nm key">{parts.shortName(m)}</span><span class="d"><parts.MathText text={m.summary} /></span></button></li>
            {/each}
          </ul>
        </section>
      {/each}
      {#if !methods.length}<p class="empty">沒有符合「{app.lib.q}」的方法。<button type="button" class="lk" onclick={clear}>清除條件</button></p>{/if}
    {:else}
      <div class="tools">
        <span aria-live="polite">{rows.length} 篇{dirty ? "符合條件" : ""}</span>
        {#if dirty}<button type="button" class="lk" onclick={clear}>清除條件</button>{/if}
        {#if rows.length}
          <span class="sp"></span>
          <button type="button" class="btn sm" onclick={() => copy(rows.map(line).join("\n"), `已複製 ${rows.length} 篇的 Markdown 清單`)}>複製 Markdown</button>
          <button type="button" class="btn sm" onclick={() => copy(bib(rows), `已複製 ${rows.length} 篇的 BibTeX`)}>複製 BibTeX</button>
        {/if}
      </div>
      {#each groups as [g, l] (g)}
        {#if l.length}<section>{#if g}<h3>{g}<span>{l.length}</span></h3>{/if}<ul class="rows">{#each l as p (p.id)}{@render row(p, true)}{/each}</ul></section>{/if}
      {/each}
      {#if words.length}
        <p class="empty">{rows.length ? "還要找別的？" : `沒有符合「${app.lib.q}」的論文。`}<button type="button" class="lk" onclick={() => { app.gq = app.lib.q; openGlossary({}); }}>到術語百科搜尋</button>
          <a href="https://arxiv.org/search/?query={encodeURIComponent(app.lib.q)}&searchtype=all" target="_blank" rel="noopener noreferrer">到 arXiv 搜尋</a></p>
      {/if}
    {/if}
  {/if}
</main>

<style>
  .pp{display:flex;flex-direction:column;gap:20px;;min-width:0;padding-bottom:40px;scroll-margin-top:12px}
  h1{white-space:normal;margin:0;font-size:1.5rem;font-weight:600;line-height:1.35;overflow-wrap:anywhere}
  h2{margin:0 0 6px;font-size:var(--fs-ui);font-weight:600}
  section{min-width:0}
  .intro p,.hint{margin:4px 0 0;color:var(--muted);line-height:1.7}
  .hint{font-size:var(--fs-ui);max-width:44em}
  .lk{all:unset;cursor:pointer;text-decoration:underline;text-decoration-color:var(--edge);text-underline-offset:3px;overflow-wrap:anywhere}
  .lk:hover{text-decoration-color:currentColor}
  .lk:focus-visible,.r:focus-visible{outline:2px solid var(--accent);outline-offset:2px;border-radius:var(--r-sm)}

  .bar{display:flex;flex-direction:column;gap:10px}
  .line{display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center}
  .q{flex:1 1 320px;max-width:560px}
  .line label{display:inline-flex;align-items:center;gap:6px;font-size:var(--fs-label);color:var(--muted)}
  .line select{color:var(--fg);font-size:var(--fs-label);padding:5px 8px;max-width:15em}
  .ck{cursor:pointer}
  .ck input{accent-color:var(--accent);margin:0}
  .tagbox summary{cursor:pointer;font-size:var(--fs-label);color:var(--muted);width:fit-content}
  .tagbox[open] summary{margin-bottom:8px}
  .tags{display:flex;flex-direction:column;gap:8px}
  .tg{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
  .gl{flex:0 0 3em;font-size:var(--fs-label);color:var(--muted)}
  .tag{font:inherit;font-size:var(--fs-label);line-height:1.4;cursor:pointer;border:1px solid var(--line);background:none;color:var(--fg);border-radius:var(--r-sm);padding:3px 8px}
  .tag span{margin-left:5px;color:var(--muted);font-variant-numeric:tabular-nums}
  .tag:hover{border-color:var(--edge)}
  .tag[aria-pressed="true"]{background:var(--accent);border-color:var(--accent);color:var(--accent-fg)} .tag[aria-pressed="true"] span{color:inherit}
  .pt{display:flex;flex-wrap:wrap;gap:2px 12px;margin:-4px 0 0;padding:0 4px 8px calc(4.6em * .93 + 23px)}
  .pt button{all:unset;cursor:pointer;font-size:var(--fs-label);color:var(--muted)}
  .pt button:hover{color:var(--fg);text-decoration:underline;text-underline-offset:3px} .pt [aria-pressed="true"]{color:var(--fg);font-weight:600}
  .tag:focus-visible,.pt button:focus-visible,.tagbox summary:focus-visible{outline:2px solid var(--accent);outline-offset:2px;border-radius:var(--r-sm)}
  .tools{display:flex;flex-wrap:wrap;gap:8px 12px;align-items:center;font-size:var(--fs-label);color:var(--muted);border-top:1px solid var(--line);padding-top:12px;margin-bottom:-6px}
  .sp{flex:1}
  .said{position:fixed;left:50%;bottom:24px;transform:translateX(-50%);z-index:20;pointer-events:none}
  .said span{display:block;background:var(--fg);color:var(--bg);border-radius:var(--r);padding:8px 14px;font-size:var(--fs-label);white-space:nowrap}

  .rows{list-style:none;margin:0;padding:0;border-top:1px solid var(--line)}
  .rows li{border-bottom:1px solid var(--line)}
  .rows li:hover{background:var(--sh-bg)}
  .mark{background:var(--sh-bg);box-shadow:inset 0 0 0 1px var(--edge)}
  .r{all:unset;box-sizing:border-box;width:100%;cursor:pointer;display:grid;grid-template-columns:4.6em minmax(0,2fr) minmax(0,5fr);gap:2px 16px;padding:8px 4px;align-items:baseline;font-size:var(--fs-ui)}
  a.r:hover .nm{text-decoration:underline;text-underline-offset:3px}
  .yr{color:var(--muted);font-size:var(--fs-label);font-variant-numeric:tabular-nums}
  .nm{overflow-wrap:anywhere;line-height:1.5}
  .key{font-weight:600}
  .d{color:var(--muted);line-height:1.6;min-width:0;overflow-wrap:anywhere}

  .back{align-self:flex-start}
  .crumb{color:var(--muted);font-size:var(--fs-label);margin-bottom:-12px}
  .card{border:1px solid var(--line);background:var(--panel);border-radius:var(--r-lg);padding:18px 22px;min-width:0}
  .card :global(h1){white-space:normal;font-size:1.35rem}
  .card :global(.figs){display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));gap:10px;align-items:start}
  .card :global(.figs figure){max-width:520px}
  .tabs{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:var(--fs-label);border-block:1px solid var(--line);padding:10px 0}
  .tabs [aria-current]{font-weight:600;text-decoration:none}
  .th{display:flex;flex-wrap:wrap;gap:10px 24px;justify-content:space-between;align-items:flex-start}
  .th > div:first-child{flex:1 1 420px;min-width:0}
  .th p{margin:0;line-height:1.8;max-width:46em}
  .big{font-size:1.25rem;margin-bottom:4px}
  .big span,h3 span{margin-left:8px;color:var(--muted);font-weight:400;font-size:var(--fs-label);font-variant-numeric:tabular-nums}
  .acts{display:flex;gap:8px}
  .legend{margin:-8px 0 0;font-size:var(--fs-label);color:var(--muted)} .legend b{color:var(--fg);font-weight:500}
  section{scroll-margin-top:12px}
  h3{margin:0 0 6px;font-size:var(--fs-title);font-weight:600}
  .desc{margin:-2px 0 8px;color:var(--muted);line-height:1.7;max-width:46em}
  .tm{margin:8px 0 0;font-size:var(--fs-label);color:var(--muted);display:flex;flex-wrap:wrap;gap:4px 12px}
  .topics{list-style:none;margin:0;padding:0;border-top:1px solid var(--line)}
  .topics li{border-bottom:1px solid var(--line)}
  .topics button{all:unset;box-sizing:border-box;width:100%;cursor:pointer;display:grid;grid-template-columns:13em 4em minmax(0,1fr);gap:2px 16px;padding:11px 4px;align-items:baseline;font-size:var(--fs-ui)}
  .topics button:hover{background:var(--sh-bg)}
  .topics button:focus-visible{outline:2px solid var(--accent);outline-offset:-2px}
  .topics b{font-weight:600}
  .pn{display:flex;justify-content:space-between;gap:8px}
  .tl{display:flex;flex-wrap:wrap;gap:6px 14px;margin:0}
  .empty{margin:0;color:var(--muted);line-height:1.9;display:flex;flex-wrap:wrap;gap:4px 14px}
  .empty .lk,.empty a{color:var(--fg);text-underline-offset:3px}
  @media (max-width:620px){
    .r{grid-template-columns:4.6em minmax(0,1fr)}
    .d{grid-column:2}
    .topics button{grid-template-columns:minmax(0,1fr) auto} .topics .d{grid-column:1/-1}
    .card{padding:14px}
    .gl{flex-basis:100%}
    .line label{flex:1 1 calc(50% - 14px)} .line select{flex:1;min-width:0;max-width:none}
  }
  @media (pointer:coarse){ .tabs{gap:14px 18px} .tm{gap:12px 14px} .tag{padding:8px 11px} .pt{gap:10px 16px} .ck input{width:20px;height:20px} }
</style>
