<script>
  import { app, loadEngine, loadTraceIndex, openFromUrl, writeViewUrl, loadModel, loadPreset, goHome, goGraph, openGlossary, openPapers, openTrends } from "./lib/app.svelte.js";
  import { INFO } from "./lib/presets.js";
  import ModelPicker from "./components/ModelPicker.svelte";
  import Callout from "./components/Callout.svelte";
  import DataNotice from "./components/DataNotice.svelte";
  import AuthPanel from "./components/AuthPanel.svelte";
  import Home from "./components/Home.svelte";
  import PageLoading from "./components/PageLoading.svelte";
  import { pages, loadPage, preload } from "./lib/pages.svelte.js";

  const draft = $derived(app.spec?.draft);
  const Page = $derived(pages.views[app.page]), Terms = $derived(pages.views.terms);
  // 只下載正在看的那一頁；頁面好了再下載術語的提示框和抽屜
  $effect(() => { if (app.page !== "home") preload(app.page); });
  // 論文庫的論文、術語百科的內文先下載，不要互搶頻寬；術語百科自己會載入需要的部分
  $effect(() => { if (Page && app.page !== "glossary" && (app.page !== "papers" || pages.views.library)) preload("terms"); });
  $effect(() => { if (app.page === "glossary") preload(app.gSel.cmp ? "compare" : "card"); });
  // 卡片下載不到時改開整頁，那裡會顯示原因
  $effect(() => { const id = app.drawer; if (id && !Terms) loadPage("terms").catch(() => { if (app.drawer === id) openGlossary({ term: id }); }); });
  // 首頁看得到之後，趁空檔先下載其他頁的外框和畫圖的程式，點過去就不用等。開了省流量模式就不要
  $effect(() => {
    if (app.page !== "home" || navigator.connection?.saveData) return;
    const t = setTimeout(async () => {
      for (const f of [() => Promise.all([loadPage("graph"), loadEngine()]), () => loadPage("papers"), () => loadPage("glossary"), () => loadPage("trends")]) { if (app.page !== "home") return; await f().catch(() => {}); }
    }, 1500);
    return () => clearTimeout(t);
  });
  /** 滑鼠移到、鍵盤移到或手指碰到按鈕時就先下載 */
  const early = k => { const f = () => preload(k); return { onpointerenter: f, onfocus: f }; };

  loadTraceIndex();
  // 網址決定模型和畫面設定（精度、分頁、context…）；上一頁 / 下一頁照網址重新打開
  openFromUrl();
  $effect(() => { app.id; app.precision; app.tab; app.mem.ctx; app.mem.batch; app.mem.kvBits; app.configSrc; writeViewUrl(); });
</script>

<svelte:window onpopstate={() => openFromUrl()} />

<div class="wrap">
  <header>
    <div class="bar">
      <h1><a href="./" onclick={e => { e.preventDefault(); goHome(); }}>ModelAtlas</a></h1>
      <nav class="top" aria-label="主要頁面">
        <button type="button" {...early("graph")} aria-current={app.page === "graph" ? "page" : undefined} onclick={goGraph}>模型計算圖</button>
        <button type="button" {...early("glossary")} aria-current={app.page === "glossary" ? "page" : undefined} onclick={() => openGlossary(app.page === "glossary" ? app.gSel : {})}>術語百科</button>
        <button type="button" {...early("papers")} aria-current={app.page === "papers" ? "page" : undefined} onclick={() => openPapers(app.page === "papers" ? app.gSel : {})}>論文庫</button>
        <button type="button" {...early("trends")} aria-current={app.page === "trends" ? "page" : undefined} onclick={() => openTrends(app.page === "trends" ? app.gSel : {})}>最新趨勢</button>
      </nav>
      {#if app.page === "graph"}<ModelPicker />{/if}
    </div>
    {#if app.page === "home" || app.page === "graph"}<AuthPanel />{/if}
    {#if app.page === "graph"}
    {#each app.msgs as m}
      {#if m.kind === "info"}<div class="msg info">{m.text}</div>
      {:else}
        {#snippet more()}{m.detail}{/snippet}
        {#snippet acts()}
          {#if m.reload}<button class="btn sm" type="button" onclick={() => location.reload()}>重新整理</button>{/if}
          {#if m.retry}<button class="btn sm" type="button" disabled={app.loading} onclick={() => loadModel(m.retry)}>重試</button>{/if}
          {#if m.near?.length}<span class="near">相近的內建模型：{#each m.near as id, i}{i ? "、" : ""}<button type="button" class="nb" onclick={() => (INFO[id] ? loadPreset(id) : loadModel(id))}>{id}</button>{/each}</span>{/if}
        {/snippet}
        <Callout kind={m.kind} title={m.title || (m.kind === "err" ? "錯誤" : "注意")} detail={m.detail ? more : undefined} detailLabel="哪些欄位是推測的"
          actions={m.reload || m.retry || m.near?.length ? acts : undefined}>
          {m.text}
        </Callout>
      {/if}
    {/each}
    {#if !draft}<DataNotice />{/if}
    {/if}
  </header>

  <!-- 主要內容：摘要卡 + 計算圖／權重／Trace（和側欄的重點） -->
  {#if app.page === "home"}
    <Home />
  {:else if Page}
    <Page />
  {:else}
    <PageLoading name={app.page} />
  {/if}
</div>

{#if Terms}<Terms />{/if}

<style>
  header{display:flex;flex-direction:column;gap:8px}
  .bar{display:flex;align-items:center;gap:8px 16px;flex-wrap:wrap}
  .bar > :global(.picker){flex:1 1 320px;max-width:640px}
  h1{margin:0;font-size:1.1rem;font-weight:600}
  h1 a{color:inherit;text-decoration:none}
  .top{display:flex;gap:2px;border:1px solid var(--line);border-radius:var(--r);padding:2px;background:var(--panel)}
  .top button{all:unset;cursor:pointer;padding:4px 12px;border-radius:var(--r-sm);font-size:var(--fs-ui);color:var(--muted)}
  .top button:hover{color:var(--fg)}
  .top button[aria-current="page"]{background:var(--accent);color:var(--accent-fg)}
  .top button:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
  @media (max-width:560px){ .top{width:100%} .top button{flex:1 1 auto;text-align:center;padding:4px 6px;white-space:nowrap} }
  @media (max-width:560px){ .bar > :global(.picker){order:3;flex-basis:100%;max-width:none} }
  .near{align-self:center;color:var(--muted);font-size:var(--fs-label);line-height:1.6}
  .nb{all:unset;cursor:pointer;color:var(--fg);font-family:var(--font-mono);text-decoration:underline;text-decoration-color:var(--line);text-underline-offset:3px}
  .nb:hover{text-decoration-color:currentColor}
  .nb:focus-visible{outline:2px solid var(--accent);outline-offset:2px;border-radius:var(--r-sm)}
  @media (pointer:coarse){ .nb{display:inline-block;padding-block:8px;margin-block:-8px} }
  @media (min-width:1180px){
    :global(.wrap){max-width:1560px}
  }
</style>
