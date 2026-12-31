<!--
  術語百科（?page=glossary）：左邊是目錄和搜尋，右邊是選中的術語卡片或比較表；什麼都沒選時是百科首頁。
  目錄：大分區（SECTIONS）→ 類別（可收合）→ 小分組；比較表另外一組。
  搜尋：名稱 / 縮寫 / 別名完全符合的排最前面，↑↓ 選擇、Enter 打開。窄螢幕上目錄和內容分兩頁，內容頁有「返回目錄」。
-->
<script>
  import { app, openGlossary, goGraph, backToToc, openPapers } from "../lib/app.svelte.js";
  import index from "../lib/glossaryIndex.js?computed";
  import { pages, preload } from "../lib/pages.svelte.js";
  import { SECTIONS, CAT_COLOR, groupsOf, shortName, searchGlossary, sectionOf } from "../lib/glossarySections.js";
  import { isResearch, paperUrl } from "../lib/research.js";
  import papers from "../lib/termPapers.js?computed";
  import usage from "../lib/termModels.js?computed";
  import TermModels from "./TermModels.svelte";
  import PageLoading from "./PageLoading.svelte";
  import Toggle from "./Toggle.svelte";
  import { tick } from "svelte";

  // 目錄只有名稱和摘要；內文依類別下載，完整的術語資料（full）最後才在背景下載
  const TERMS = index.terms, COMPARISONS = index.comparisons;
  const TERM_BY_ID = new Map(TERMS.map(t => [t.id, t])), CORE_TERMS = TERMS.filter(t => !isResearch(t.id));
  const full = $derived(pages.views.full), card = $derived(pages.views.card), compare = $derived(pages.views.compare);
  /** 目前的模型有沒有用到這個術語 */
  const used = t => !!full?.applies(full.TERM_BY_ID.get(t.id), app.spec);

  let q = $state(app.gq || ""), onlyThis = $state(false), active = $state(0), input = $state(), detail = $state();
  $effect(() => { if (app.gq) { q = app.gq; app.gq = ""; tick().then(() => input?.focus()); } });

  const term = $derived(app.gSel.term ? TERM_BY_ID.get(app.gSel.term) : null);
  const table = $derived(app.gSel.cmp ? COMPARISONS.find(c => c.id === app.gSel.cmp) : null);
  const textKey = $derived(term ? "text:" + term.cat : "");
  const text = $derived(term ? pages.views[textKey]?.[term.id] ?? full?.TERM_BY_ID.get(term.id) : null);
  /** 還缺哪一份資料（空字串是都有了） */
  const waiting = $derived(term ? (!text ? textKey : !card ? "card" : "") : table && !compare ? "compare" : "");
  $effect(() => { if (term && !text) preload(textKey); });
  $effect(() => { if (term) preload("card"); else if (table) preload("compare"); });
  $effect(() => { if (!waiting) preload("full"); });
  const list = $derived(onlyThis && app.spec && full ? CORE_TERMS.filter(used) : CORE_TERMS);
  // 搜尋連研究中的方法一起找（標「論文」，點了會到論文庫）
  const pool = $derived(onlyThis && app.spec && full ? full.TERMS.filter(used) : full?.TERMS ?? TERMS);
  const results = $derived(searchGlossary(q, pool, COMPARISONS).slice(0, 60));
  $effect(() => { q; active = 0; });

  // 類別預設收合，選中的術語所在的類別自動打開
  let openCats = $state(new Set());
  $effect(() => { if (term && !openCats.has(term.cat)) openCats = new Set([...openCats, term.cat]); });
  // 百科首頁的卡片：每類先列 CHIPS 個，按「還有 N 個」在原地展開，有小分組的類別會依小分組列出
  const CHIPS = 10;
  let moreCats = $state(new Set());
  const toggleMore = c => { const s = new Set(moreCats); s.has(c) ? s.delete(c) : s.add(c); moreCats = s; };
  const toggleCat = c => { const s = new Set(openCats); s.has(c) ? s.delete(c) : s.add(c); openCats = s; };
  const count = c => list.filter(t => t.cat === c).length;

  // 依技術找模型：類別 → 術語，用到的模型多的在前
  const TECHS = SECTIONS.flatMap(x => x.cats).map(c => [c, CORE_TERMS.filter(t => t.cat === c && usage[t.id]).sort((a, b) => usage[b.id].n - usage[a.id].n)]).filter(([, l]) => l.length);
  let models = $state();

  // 同一類別裡的上一個 / 下一個
  const siblings = $derived(term ? groupsOf(term.cat, CORE_TERMS).flatMap(([, l]) => l) : []);
  const idx = $derived(term ? siblings.findIndex(t => t.id === term.id) : -1);
  const refs = $derived(term ? papers[term.id] : null);
  const tables = $derived(term ? COMPARISONS.filter(c => c.rows.some(r => r.term === term.id)) : []);

  // 換內容時捲回頂端；窄螢幕上目錄和內容是兩頁
  $effect(() => { app.gSel; if (detail && detail.getBoundingClientRect().top < 0) detail.scrollIntoView({ block: "start" }); });

  /** 打開術語並直接捲到模型名單。卡片的內文到了之後高度才會定下來，所以等它畫好再捲 */
  let toModels = $state(false);
  function openModels(id) { toModels = true; openGlossary({ term: id }); }
  $effect(() => { if (toModels && term && !waiting && models) { toModels = false; tick().then(() => models?.scrollIntoView({ block: "start" })); } });

  function pick(r) {
    if (!r) return;
    openGlossary(r.kind === "term" ? { term: r.item.id } : { cmp: r.item.id });
  }
  function keys(e) {
    if (!q.trim()) return;
    if (e.key === "ArrowDown") { e.preventDefault(); active = Math.min(results.length - 1, active + 1); scrollActive(); }
    else if (e.key === "ArrowUp") { e.preventDefault(); active = Math.max(0, active - 1); scrollActive(); }
    else if (e.key === "Enter") { e.preventDefault(); pick(results[active]); }
    else if (e.key === "Escape") q = "";
  }
  const scrollActive = () => tick().then(() => document.querySelector(".g-res .on")?.scrollIntoView({ block: "nearest" }));
  function globalKey(e) {
    const tag = e.target?.tagName;
    if (e.key === "/" && tag !== "INPUT" && tag !== "TEXTAREA" && !e.target?.isContentEditable) { e.preventDefault(); input?.focus(); input?.select(); }
  }
  const has = $derived(!!(term || table));
</script>

<svelte:window onkeydown={globalKey} />

{#snippet chip(t)}<button type="button" class="chip" class:used={used(t)} title={t.summary} onclick={() => openGlossary({ term: t.id })}>{shortName(t)}</button>{/snippet}
{#snippet more(c, n)}<button type="button" class="chip more" aria-expanded={moreCats.has(c)} onclick={() => toggleMore(c)}>{moreCats.has(c) ? "收合" : `還有 ${n - CHIPS} 個`}</button>{/snippet}

<div class="gp" class:has>
  <aside class="nav" aria-label="術語目錄">
    <div class="search">
      <input class="input" type="search" bind:this={input} bind:value={q} onkeydown={keys}
        placeholder="搜尋術語、縮寫或中文（按 / ）" aria-label="搜尋術語" aria-controls="g-res" autocomplete="off" />
      {#if app.spec}<Toggle bind:checked={onlyThis} label="只看 {app.id.split('/').pop()} 用到的" />{/if}
    </div>

    {#if q.trim()}
      <ul class="g-res" id="g-res" role="listbox" aria-label="搜尋結果">
        {#each results as r, i}
          {@const sel = r.kind === "term" ? app.gSel.term === r.item.id : app.gSel.cmp === r.item.id}
          <li role="option" aria-selected={sel}>
            <button type="button" class:on={i === active} class:sel onmouseenter={() => (active = i)} onclick={() => pick(r)}>
              {#if r.kind === "term"}
                <span class="rn"><i class="sw" style:--cc="var(--{CAT_COLOR[r.item.cat]})"></i>{r.item.name}{#if r.item.abbr && r.item.abbr !== r.item.name}<span class="ab">{r.item.abbr}</span>{/if}{#if isResearch(r.item.id)}<span class="tag">論文</span>{/if}</span>
                <span class="rs">{r.item.summary}</span>
              {:else}
                <span class="rn"><span class="tag">比較表</span>{r.item.title}</span>
              {/if}
            </button>
          </li>
        {:else}
          <li class="none">沒有符合的術語。試試英文縮寫（例如 GQA）或中文（例如 量化）</li>
        {/each}
      </ul>
    {:else}
      <nav class="toc">
        <button type="button" class="home" class:sel={!has} onclick={() => openGlossary({})}>百科首頁</button>
        {#each SECTIONS as s}
          <div class="sec">
            <div class="sh">{s.title}</div>
            {#each s.cats.filter(c => count(c)) as c}
              {@const open = openCats.has(c)}
              <button type="button" class="cat" aria-expanded={open} onclick={() => toggleCat(c)} style:--cc="var(--{CAT_COLOR[c]})">
                <svg class="chev" class:open viewBox="0 0 16 16" aria-hidden="true"><path d="M6 4l4 4-4 4" /></svg><i class="sw"></i>{c}<span class="n">{count(c)}</span>
              </button>
              {#if open}
                <div class="terms">
                  {#each groupsOf(c, list) as [g, ts]}
                    {#if g}<div class="sub">{g}</div>{/if}
                    {#each ts as t (t.id)}
                      <button type="button" class="t" class:sel={app.gSel.term === t.id} class:used={used(t)}
                        aria-current={app.gSel.term === t.id ? "page" : undefined} onclick={() => openGlossary({ term: t.id })}>{shortName(t)}</button>
                    {/each}
                  {/each}
                </div>
              {/if}
            {/each}
          </div>
        {/each}
        <div class="sec">
          <div class="sh">比較表</div>
          {#each COMPARISONS as c}
            <button type="button" class="t cmpl" class:sel={app.gSel.cmp === c.id} onclick={() => openGlossary({ cmp: c.id })}>{c.title.split("：")[0]}</button>
          {/each}
        </div>
      </nav>
    {/if}
  </aside>

  <main class="detail" bind:this={detail}>
    {#if has}<button type="button" class="btn sm back" onclick={backToToc}>← 目錄</button>{/if}
    {#if term}
      {@const sec = sectionOf(term.cat)}
      <div class="crumb"><span>{sec?.title}</span><span aria-hidden="true">›</span><span style:color="var(--{CAT_COLOR[term.cat]})">{term.cat}</span>
        {#if usage[term.id]}<button type="button" class="link jump" onclick={() => models?.scrollIntoView({ block: "start" })}>{usage[term.id].n} 個內建模型用到</button>{/if}</div>
      {#if waiting}<PageLoading name={waiting} />{:else}{#key term.id}<div class="card"><card.TermCard term={text} variant="full" headingLevel={1} showCat={false} /></div>{/key}{/if}
      {#if usage[term.id]}<div class="um" bind:this={models}>{#key term.id}<TermModels name={shortName(term)} use={usage[term.id]} />{/key}</div>{/if}
      {#if tables.length}
        <div class="also">
          <span>放在一起比：</span>
          {#each tables as c}<button type="button" class="btn sm" onclick={() => openGlossary({ cmp: c.id })}>{c.title.split("：")[0]}</button>{/each}
        </div>
      {/if}
      {#if refs}
        <div class="also">
          <span>相關論文：</span>
          {#each refs.list as [id, name, year, title]}<a class="btn sm" href={paperUrl(id)} target="_blank" rel="noopener noreferrer" {title}>{name}（{year}）</a>{/each}
          {#if refs.more}<button type="button" class="link" onclick={() => openPapers({}, { view: "list", q: shortName(term), sort: "rel" })}>在論文庫找更多</button>{/if}
        </div>
      {/if}
      <div class="pn">
        {#if idx > 0}<button type="button" class="btn sm" onclick={() => openGlossary({ term: siblings[idx - 1].id })}>← {shortName(siblings[idx - 1])}</button>{:else}<span></span>{/if}
        {#if idx >= 0 && idx < siblings.length - 1}<button type="button" class="btn sm" onclick={() => openGlossary({ term: siblings[idx + 1].id })}>{shortName(siblings[idx + 1])} →</button>{/if}
      </div>
    {:else if table}
      {#if waiting}<PageLoading name={waiting} />{:else}{#key table.id}<compare.CompareTable table={compare.COMPARISON_BY_ID.get(table.id)} headingLevel={1} />{/key}{/if}
    {:else if app.gSel.term || app.gSel.cmp}
      <p class="miss">找不到「{app.gSel.term || app.gSel.cmp}」，可能改名了。用左邊的搜尋找找看。</p>
    {:else}
      <header class="intro">
        <h1>術語百科</h1>
        <p>{CORE_TERMS.length} 個成熟、常用或正熱門的術語，{COMPARISONS.length} 張比較表，每個都有白話說明、圖解和優缺點。還在研究階段的方法放在<button type="button" class="link" onclick={() => openPapers({})}>論文庫</button>。在任何頁面按 <kbd>/</kbd> 搜尋。</p>
        {#if app.spec}<p class="cur">目前載入的模型是 <b>{app.id}</b>；目錄裡粗體的術語是它用到的。<button type="button" class="link" onclick={goGraph}>回到計算圖</button></p>{/if}
      </header>
      <details class="tech">
        <summary>依技術找模型<span>選一個技術，看哪些內建模型用到它</span></summary>
        <dl>
          {#each TECHS as [c, l]}
            <dt>{c}</dt>
            <dd class="chips" style:--cc="var(--{CAT_COLOR[c]})">{#each l as t (t.id)}<button type="button" class="chip" title={t.summary} onclick={() => openModels(t.id)}>{shortName(t)}<span class="cn">{usage[t.id].n}</span></button>{/each}</dd>
          {/each}
        </dl>
      </details>
      {#each SECTIONS as s}
        <section class="ov">
          <h2>{s.title}<span>{s.desc}</span></h2>
          <div class="cats">
            {#each s.cats.filter(c => count(c)) as c}
              {@const gs = groupsOf(c, list)}
              {@const ts = gs.flatMap(([, l]) => l)}
              {@const all = moreCats.has(c)}
              <div class="cc" style:--cc="var(--{CAT_COLOR[c]})">
                <button type="button" class="ct" onclick={() => { openCats = new Set([...openCats, c]); openGlossary({ term: ts[0].id }); }}><i class="sw"></i>{c}<span class="n">{ts.length}</span></button>
                {#if all && gs.length > 1}
                  {#each gs as [g, l]}
                    <div class="grp"><div class="gh">{g}<span>{l.length}</span></div><div class="chips">{#each l as t (t.id)}{@render chip(t)}{/each}</div></div>
                  {/each}
                  <div class="chips">{@render more(c, ts.length)}</div>
                {:else}
                  <div class="chips">
                    {#each all ? ts : ts.slice(0, CHIPS) as t (t.id)}{@render chip(t)}{/each}
                    {#if ts.length > CHIPS}{@render more(c, ts.length)}{/if}
                  </div>
                {/if}
              </div>
            {/each}
          </div>
        </section>
      {/each}
      <section class="ov">
        <h2>比較表<span>同一類設計放在一起看差在哪</span></h2>
        <div class="tables">
          {#each COMPARISONS as c}
            {@const lead = c.intro.split("。")[0] + "。"}
            <button type="button" class="tb" onclick={() => openGlossary({ cmp: c.id })}>
              <b>{c.title}</b><span>{#if card && lead.includes("$")}<card.MathText text={lead} />{:else}{lead}{/if}</span>
            </button>
          {/each}
        </div>
      </section>
    {/if}
  </main>
</div>

<style>
  /* app.css 的 h1 是 nowrap（給頂端的標題用），這裡的標題要能換行 */
  .gp :global(h1){white-space:normal}
  .gp{display:grid;grid-template-columns:minmax(240px,300px) minmax(0,1fr);gap:24px;align-items:start}
  .nav{position:sticky;top:12px;max-height:calc(100dvh - 24px);display:flex;flex-direction:column;gap:10px;min-width:0}
  .search{display:flex;flex-direction:column;gap:8px}
  .search .input{width:100%}
  .toc,.g-res{overflow:auto;overscroll-behavior:contain;padding-right:4px;margin:0}
  .g-res{list-style:none;padding:0;display:flex;flex-direction:column;gap:2px}
  .g-res button{all:unset;box-sizing:border-box;display:flex;flex-direction:column;gap:2px;width:100%;padding:7px 10px;border-radius:var(--r);cursor:pointer}
  .g-res button.on{background:var(--sh-bg)}
  .g-res button.sel{box-shadow:inset 2px 0 0 var(--accent)}
  .g-res button:focus-visible{outline:2px solid var(--accent)}
  .rn{display:flex;align-items:center;gap:6px;font-weight:500}
  .ab{color:var(--muted);font-family:var(--font-mono);font-size:var(--fs-meta);font-weight:400}
  .rs{color:var(--muted);font-size:var(--fs-label);line-height:1.5;display:-webkit-box;-webkit-line-clamp:2;line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
  .tag{font-size:var(--fs-meta);border:1px solid var(--line);border-radius:var(--r-sm);padding:0 5px;color:var(--muted);font-weight:400;flex:none}
  .none{color:var(--muted);font-size:var(--fs-label);padding:8px 10px;line-height:1.6}

  .toc{display:flex;flex-direction:column;gap:14px}
  .sec{display:flex;flex-direction:column;gap:1px}
  .sh{font-size:var(--fs-meta);color:var(--muted);padding:0 8px 4px}
  .home,.cat,.t{all:unset;box-sizing:border-box;cursor:pointer;border-radius:var(--r-sm);padding:5px 8px;font-size:var(--fs-ui);display:flex;align-items:center;gap:6px;width:100%}
  .home:hover,.cat:hover,.t:hover{background:var(--sh-bg)}
  .home:focus-visible,.cat:focus-visible,.t:focus-visible,.chip:focus-visible,.ct:focus-visible,.tb:focus-visible{outline:2px solid var(--accent);outline-offset:1px}
  .home.sel,.t.sel{background:var(--sh-bg);font-weight:500;box-shadow:inset 2px 0 0 var(--accent)}
  .chev{width:12px;height:12px;fill:none;stroke:var(--muted);stroke-width:1.6;stroke-linecap:round;stroke-linejoin:round;transition:transform .12s;flex:none}
  .chev.open{transform:rotate(90deg)}
  .sw{width:8px;height:8px;border-radius:2px;background:var(--cc);flex:none;display:inline-block}
  .n{margin-left:auto;color:var(--muted);font-size:var(--fs-meta);font-variant-numeric:tabular-nums}
  .terms{display:flex;flex-direction:column;padding:2px 0 6px 18px;border-left:1px solid var(--line);margin-left:13px}
  .sub{font-size:var(--fs-meta);color:var(--muted);padding:6px 8px 2px}
  .t{font-size:var(--fs-label);padding:4px 8px}
  .t.used{font-weight:600}
  .cmpl{line-height:1.4}

  .detail{min-width:0;display:flex;flex-direction:column;gap:14px;scroll-margin-top:12px}
  .back{display:none;align-self:flex-start}
  .crumb{display:flex;gap:6px;color:var(--muted);font-size:var(--fs-label)}
  .card{border:1px solid var(--line);background:var(--panel);border-radius:var(--r-lg);padding:16px 20px}
  .card :global(h1){font-size:1.35rem}
  /* 寬螢幕上圖解兩張並排，不要撐滿整個寬度 */
  .card :global(.figs){display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));gap:10px;align-items:start}
  .card :global(.figs figure){max-width:520px}
  .also{display:flex;flex-wrap:wrap;align-items:center;gap:6px;font-size:var(--fs-label);color:var(--muted)}
  .um{scroll-margin-top:12px}
  .jump{margin-left:auto}
  .tech{border-block:1px solid var(--line);padding:10px 0}
  .tech summary{cursor:pointer;font-weight:600}
  .tech summary:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
  .tech summary span{margin-left:10px;font-size:var(--fs-label);font-weight:400;color:var(--muted)}
  .tech dl{display:grid;grid-template-columns:max-content minmax(0,1fr);gap:10px 16px;margin:12px 0 4px}
  .tech dt{font-size:var(--fs-label);color:var(--muted);padding-top:3px}
  .tech dd{margin:0}
  .cn{margin-left:5px;color:var(--muted);font-size:var(--fs-meta);font-variant-numeric:tabular-nums}
  .pn{display:flex;justify-content:space-between;gap:8px}
  .miss{color:var(--muted)}

  .intro h1{margin:0 0 6px;font-size:1.5rem;font-weight:600}
  .intro p{margin:0;color:var(--muted);line-height:1.7}
  .intro .cur{margin-top:6px}
  kbd{font-family:var(--font-mono);font-size:var(--fs-meta);border:1px solid var(--line);border-bottom-width:2px;border-radius:var(--r-sm);padding:0 5px;background:var(--panel)}
  .link{all:unset;cursor:pointer;text-decoration:underline;text-underline-offset:3px;margin-left:6px;color:var(--fg)}
  .ov h2{margin:8px 0 10px;font-size:var(--fs-title);font-weight:600;display:flex;align-items:baseline;gap:10px;flex-wrap:wrap}
  .ov h2 span{font-size:var(--fs-label);color:var(--muted);font-weight:400}
  .cats{display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:10px}
  .cc{border:1px solid var(--line);border-top:3px solid var(--cc);background:var(--panel);border-radius:var(--r);padding:10px 12px;display:flex;flex-direction:column;gap:8px}
  .ct{all:unset;cursor:pointer;display:flex;align-items:center;gap:6px;font-weight:600}
  .ct:hover{text-decoration:underline;text-underline-offset:3px}
  .chips{display:flex;flex-wrap:wrap;gap:4px}
  .grp{display:flex;flex-direction:column;gap:4px}
  .gh{font-size:var(--fs-meta);color:var(--muted)}
  .gh span{margin-left:6px;font-variant-numeric:tabular-nums}
  .chip{all:unset;cursor:pointer;font-size:var(--fs-label);padding:2px 8px;border:1px solid var(--line);border-radius:var(--r-pill);background:var(--bg)}
  .chip:hover{border-color:var(--cc)}
  .chip.used{border-color:var(--cc);font-weight:600}
  .chip.more{color:var(--muted);background:none;border-style:dashed}
  .tables{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:10px}
  .tb{all:unset;box-sizing:border-box;cursor:pointer;border:1px solid var(--line);background:var(--panel);border-radius:var(--r);padding:10px 12px;display:flex;flex-direction:column;gap:4px}
  .tb:hover{border-color:var(--edge)}
  .tb span{color:var(--muted);font-size:var(--fs-label);line-height:1.6}

  /* 窄螢幕：目錄和內容分兩頁 */
  @media (max-width:820px){
    .gp{grid-template-columns:minmax(0,1fr)}
    .nav{position:static;max-height:none}
    .toc,.g-res{overflow:visible}
    .gp.has .nav{display:none}
    .gp:not(.has) .toc{display:none}
    .back{display:inline-flex}
    .card{padding:12px 14px}
    .tech dl{grid-template-columns:minmax(0,1fr);gap:4px}
    .tech dd{margin-bottom:8px}
  }
  @media (min-width:821px){ .gp:not(.has) .detail{padding-top:2px} }
</style>
