<script>
  import { app, loadModel, loadPreset, loadTraceIndex } from "./lib/app.svelte.js";
  import ModelPicker from "./components/ModelPicker.svelte";
  import Callout from "./components/Callout.svelte";
  import DataNotice from "./components/DataNotice.svelte";
  import SourceBar from "./components/SourceBar.svelte";
  import AuthPanel from "./components/AuthPanel.svelte";
  import SummaryCard from "./components/SummaryCard.svelte";
  import NotesPanel from "./components/NotesPanel.svelte";
  import Tabs from "./components/Tabs.svelte";
  import GraphView from "./components/GraphView.svelte";
  import TensorTable from "./components/TensorTable.svelte";
  import TraceView from "./components/TraceView.svelte";
  import TermPopover from "./components/TermPopover.svelte";
  import TermDrawer from "./components/TermDrawer.svelte";
  import GlossaryOverview from "./components/GlossaryOverview.svelte";

  const noTrace = $derived(app.trace.status === "notlisted" || app.trace.status === "nofetch");
  const tabs = $derived([
    { key: "graph", label: "計算圖", sub: "由 config 推算", title: "依 config.json 和架構模板畫出的結構，每種模型都有" },
    { key: "tensors", label: "權重 Tensors", sub: app.header ? "讀自實際權重檔" : "由 config 推算", title: "每個權重矩陣的名稱、形狀、精度和大小" },
    { key: "trace", label: "實際 Trace", sub: noTrace ? "這個模型還沒有" : "真的跑一次記錄下來",
      title: noTrace ? "這個模型還沒有預先跑好的 trace（只有部分內建模型有）" : "用 Transformers 真的跑一次 forward，記錄每一步運算",
      disabled: noTrace }]);
  // 換到沒有 trace 的模型時，從 Trace 分頁切回計算圖
  $effect(() => { if (noTrace && app.tab === "trace") app.tab = "graph"; });
  const MODES = [["overview", "高層"], ["default", "預設"], ["all", "全部展開"]];

  loadTraceIndex();
  let initial = null, dir = null;
  try { const q = new URL(location.href).searchParams; initial = q.get("model"); dir = q.get("dir"); } catch (_) {}
  if (initial) loadModel(initial, dir); else loadPreset("Qwen/Qwen2.5-0.5B");
</script>

<div class="wrap">
  <header>
    <div class="title">
      <h1>模型計算圖檢視器</h1>
      <button class="btn sm" type="button" onclick={() => (app.overview = true)}>術語總覽</button>
    </div>
    <p class="lead">Transformer 模型的架構百科：從選單挑一個模型，或輸入任何 Hugging Face 模型名稱（例如 <code>meta-llama/Llama-3.1-8B</code>），查它的結構、每個權重的大小，和每個設計的白話說明。</p>
    <ModelPicker />
    <SourceBar />
    <AuthPanel />
    {#each app.msgs as m}
      {#if m.kind === "info"}<div class="msg info">{m.text}</div>
      {:else}
        {#snippet more()}{m.detail}{/snippet}
        <Callout kind={m.kind} title={m.title || (m.kind === "err" ? "錯誤" : "注意")} detail={m.detail ? more : undefined} detailLabel="哪些欄位是推測的">
          {m.text}
        </Callout>
      {/if}
    {/each}
    <DataNotice />
  </header>

  {#if app.id}<SummaryCard />{/if}

  <div class="work">
    <NotesPanel />
    <div class="main">
      <Tabs {tabs} bind:current={app.tab}>
        {#snippet tools()}
          {#if app.tab === "graph"}
            {#each MODES as [k, l]}<button class="btn" type="button" aria-pressed={app.mode === k} onclick={() => { app.mode = k; app.open.clear(); }}>{l}</button>{/each}
          {/if}
        {/snippet}
      </Tabs>
      <div id="pane-graph" role="tabpanel" aria-labelledby="tab-graph" class="pane" hidden={app.tab !== "graph"}><GraphView /></div>
      <div id="pane-tensors" role="tabpanel" aria-labelledby="tab-tensors" hidden={app.tab !== "tensors"}>{#if app.tab === "tensors"}<TensorTable />{/if}</div>
      <div id="pane-trace" role="tabpanel" aria-labelledby="tab-trace" hidden={app.tab !== "trace"}><TraceView /></div>
    </div>
  </div>
</div>

<TermPopover />
<TermDrawer />
<GlossaryOverview />

<style>
  header{display:flex;flex-direction:column;gap:10px}
  .title{display:flex;align-items:center;gap:12px;justify-content:space-between}
  .lead{margin:-4px 0 0;color:var(--muted);font-size:.88rem}
  .lead code{font-size:.82rem}
  .work{display:grid;grid-template-columns:minmax(0,1fr);gap:16px;align-items:start}
  .main{display:flex;flex-direction:column;gap:10px;min-width:0}
  .pane{display:flex;flex-direction:column;gap:10px}
  [hidden]{display:none!important}
  @media (min-width:1180px){
    :global(.wrap){max-width:1560px}
    .work{grid-template-columns:minmax(0,1fr) 380px}
    .main{grid-column:1;grid-row:1}
    .work > :global(.notes){grid-column:2;grid-row:1}
  }
</style>
