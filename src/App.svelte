<script>
  import { app, loadTraceIndex, openFromUrl, writeViewUrl, loadModel, loadPreset, goHome, goGraph, openGlossary, openPapers, openTrends } from "./lib/app.svelte.js";
  import { INFO } from "./lib/presets.js";
  import ModelPicker from "./components/ModelPicker.svelte";
  import Callout from "./components/Callout.svelte";
  import DataNotice from "./components/DataNotice.svelte";
  import AuthPanel from "./components/AuthPanel.svelte";
  import SummaryCard from "./components/SummaryCard.svelte";
  import NotesPanel from "./components/NotesPanel.svelte";
  import Tabs from "./components/Tabs.svelte";
  import GraphView from "./components/GraphView.svelte";
  import TensorTable from "./components/TensorTable.svelte";
  import TraceView from "./components/TraceView.svelte";
  import TermPopover from "./components/TermPopover.svelte";
  import TermDrawer from "./components/TermDrawer.svelte";
  import GlossaryPage from "./components/GlossaryPage.svelte";
  import PapersPage from "./components/PapersPage.svelte";
  import TrendsPage from "./components/TrendsPage.svelte";
  import Home from "./components/Home.svelte";

  const noTrace = $derived(app.trace.status === "notlisted" || app.trace.status === "nofetch");
  const draft = $derived(app.spec?.draft);
  // 側欄放不下（< 1180px）時，重點整理排在計算圖後面，手機上要滑好幾屏才到：改成分頁列上的「重點」分頁
  let wide = $state(typeof matchMedia !== "function" || matchMedia("(min-width:1180px)").matches);
  $effect(() => {
    const mq = matchMedia("(min-width:1180px)");
    const set = () => (wide = mq.matches);
    set(); mq.addEventListener("change", set);
    return () => mq.removeEventListener("change", set);
  });
  $effect(() => { if (wide && app.tab === "notes") app.tab = "graph"; });
  const tabs = $derived([
    { key: "graph", label: "計算圖", title: draft ? "草稿模型及驗證流程" : "依 config.json 和架構模板畫出的結構" },
    ...(draft ? [] : [
    ...(wide ? [] : [{ key: "notes", label: "重點", title: "這個模型的重點整理和用到的術語" }]),
    { key: "tensors", label: "權重", title: app.header ? "每個權重的名稱、形狀、精度和大小（讀自實際權重檔）" : "每個權重的名稱、形狀、精度和大小（由 config 推算）" },
    { key: "trace", label: "Trace",
      title: noTrace ? "這個模型還沒有預先跑好的 trace（只有部分內建模型有）" : "用 Transformers 實際跑一次 forward，記錄每一步運算",
      disabled: noTrace, note: app.trace.status === "nofetch" ? "讀取失敗，重新整理再試" : noTrace ? "這個模型沒有" : "" }])]);
  // 換到沒有 trace 的模型時，從 Trace 分頁切回計算圖
  $effect(() => { if (noTrace && app.tab === "trace") app.tab = "graph"; });
  $effect(() => { if (draft && app.tab !== "graph") app.tab = "graph"; });
  const MODES = [["overview", "高層"], ["default", "預設"], ["all", "全部展開"]];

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
        <button type="button" aria-current={app.page === "graph" ? "page" : undefined} onclick={goGraph}>模型計算圖</button>
        <button type="button" aria-current={app.page === "glossary" ? "page" : undefined} onclick={() => openGlossary(app.page === "glossary" ? app.gSel : {})}>術語百科</button>
        <button type="button" aria-current={app.page === "papers" ? "page" : undefined} onclick={() => openPapers(app.page === "papers" ? app.gSel : {})}>論文導讀</button>
        <button type="button" aria-current={app.page === "trends" ? "page" : undefined} onclick={() => openTrends(app.page === "trends" ? app.gSel : {})}>最新趨勢</button>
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
          {#if m.retry}<button class="btn sm" type="button" disabled={app.loading} onclick={() => loadModel(m.retry)}>重試</button>{/if}
          {#if m.near?.length}<span class="near">相近的內建模型：{#each m.near as id, i}{i ? "、" : ""}<button type="button" class="nb" onclick={() => (INFO[id] ? loadPreset(id) : loadModel(id))}>{id}</button>{/each}</span>{/if}
        {/snippet}
        <Callout kind={m.kind} title={m.title || (m.kind === "err" ? "錯誤" : "注意")} detail={m.detail ? more : undefined} detailLabel="哪些欄位是推測的"
          actions={m.retry || m.near?.length ? acts : undefined}>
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
  {:else if app.page === "glossary"}
    <GlossaryPage />
  {:else if app.page === "papers"}
    <PapersPage />
  {:else if app.page === "trends"}
    <TrendsPage />
  {:else}
  <main class="content">
  {#if draft}
    <section class="draft">
      <h2>{draft.title}</h2>
      <p>{draft.caption}</p>
      <p class="draft-source">架構參考圖，呈現主要算子與資料流。{#if INFO[app.id]?.sources?.[0]} <a href={INFO[app.id].sources[0]} target="_blank" rel="noopener noreferrer">原始資料</a>{/if}</p>
    </section>
  {:else if app.spec}<SummaryCard />{/if}

  {#if app.graph}
  <div class="work" class:draft-work={draft}>
    <div class="main">
      <Tabs {tabs} bind:current={app.tab}>
        {#snippet tools()}
          {#if app.tab === "graph"}
            <div class="seg" role="group" aria-label="展開程度">
              {#each MODES as [k, l]}<button type="button" aria-pressed={app.mode === k} onclick={() => { app.mode = k; app.open.clear(); }}>{l}</button>{/each}
            </div>
          {/if}
        {/snippet}
      </Tabs>
      <div id="pane-graph" role="tabpanel" aria-labelledby="tab-graph" class="pane" hidden={app.tab !== "graph"}><GraphView /></div>
      <div id="pane-tensors" role="tabpanel" aria-labelledby="tab-tensors" hidden={app.tab !== "tensors"}>{#if app.tab === "tensors"}<TensorTable />{/if}</div>
      <div id="pane-trace" role="tabpanel" aria-labelledby="tab-trace" hidden={app.tab !== "trace"}><TraceView /></div>
      {#if !draft && !wide}<div id="pane-notes" role="tabpanel" aria-labelledby="tab-notes" hidden={app.tab !== "notes"}><NotesPanel /></div>{/if}
    </div>
    {#if !draft && wide}<NotesPanel />{/if}
  </div>
  {/if}
  </main>
  {/if}
</div>

<TermPopover />
<TermDrawer />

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
  .content{display:flex;flex-direction:column;gap:16px;min-width:0}
  .draft{border:1px solid var(--line);background:var(--panel);border-radius:var(--r);padding:12px 16px}
  .draft h2,.draft p{margin:0}
  .draft p{margin-top:6px}
  .draft-source{color:var(--muted);font-size:var(--fs-label)}
  .work{display:grid;grid-template-columns:minmax(0,1fr);gap:16px;align-items:start}
  .main{display:flex;flex-direction:column;gap:12px;min-width:0}
  .pane{display:flex;flex-direction:column;gap:8px}
  [hidden]{display:none!important}
  @media (min-width:1180px){
    :global(.wrap){max-width:1560px}
    /* 計算圖是一條直的流程，用不到很寬；多出來的寬度給側欄的說明 */
    .work{grid-template-columns:minmax(0,1fr) clamp(380px,36vw,520px)}
    .draft-work{grid-template-columns:minmax(0,1fr)}
    .main{grid-column:1;grid-row:1}
    .work > :global(.notes){grid-column:2;grid-row:1}
  }
</style>
