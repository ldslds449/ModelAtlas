<script>
  import { app, loadModel, loadPreset, loadTraceIndex, saveToken } from "./lib/app.svelte.js";
  import ModelPicker from "./components/ModelPicker.svelte";
  import Callout from "./components/Callout.svelte";
  import DataNotice from "./components/DataNotice.svelte";
  import SummaryCard from "./components/SummaryCard.svelte";
  import NotesPanel from "./components/NotesPanel.svelte";
  import Tabs from "./components/Tabs.svelte";
  import GraphView from "./components/GraphView.svelte";
  import TensorTable from "./components/TensorTable.svelte";
  import TraceView from "./components/TraceView.svelte";
  import TermPopover from "./components/TermPopover.svelte";
  import TermDrawer from "./components/TermDrawer.svelte";
  import GlossaryOverview from "./components/GlossaryOverview.svelte";

  const tabs = $derived([
    { key: "graph", label: "計算圖" },
    { key: "tensors", label: "權重 Tensors" },
    { key: "trace", label: app.trace.status === "ok" || app.trace.status === "loading" ? "實際計算圖 (Trace)" : "實際計算圖 (Trace) · 無資料" }]);
  const MODES = [["overview", "高層"], ["default", "預設"], ["all", "全部展開"]];

  loadTraceIndex();
  let initial = null;
  try { initial = new URL(location.href).searchParams.get("model"); } catch (_) {}
  if (initial) loadModel(initial); else loadPreset("Qwen/Qwen2.5-0.5B");
</script>

<div class="wrap">
  <header>
    <div class="title">
      <h1>模型計算圖檢視器</h1>
      <button class="btn sm" type="button" onclick={() => (app.overview = true)}>術語總覽</button>
    </div>
    <ModelPicker />
    <details class="adv" bind:open={app.tokenOpen}>
      <summary>Hugging Face token（選填）{#if app.token}<span class="set">· 已設定</span>{/if}</summary>
      <div class="tok">
        <p>公開模型不用填。只有 <b>gated 模型</b>（要先在 Hugging Face 模型頁按同意授權，例如 <code>meta-llama/*</code>、<code>google/gemma-*</code>）和<b>私人模型</b>需要。
          到 <a href="https://huggingface.co/settings/tokens" target="_blank" rel="noopener">huggingface.co/settings/tokens</a> 建立一個 <b>Read</b> 權限的 token 就夠了。</p>
        <div class="row">
          <input class="input" type="password" placeholder="hf_…" aria-label="Hugging Face token" autocomplete="off" bind:value={app.token} onchange={saveToken} />
          <label><input type="checkbox" bind:checked={app.remember} onchange={saveToken} /> 記在這個瀏覽器</label>
          {#if app.id && app.token}<button class="btn sm" type="button" onclick={() => { saveToken(); loadModel(app.id); }}>用 token 重新讀取</button>{/if}
        </div>
        <p class="note">token 只會放在送往 huggingface.co 的請求裡，不會送到其他地方。沒勾「記在這個瀏覽器」時，關掉或重新整理頁面就會清掉；勾了會存在這個瀏覽器的 localStorage，取消勾選就刪除。</p>
      </div>
    </details>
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
  .adv{font-size:.85rem;color:var(--muted)}
  .adv summary{cursor:pointer;width:fit-content}
  .adv .set{color:var(--ok);margin-left:4px}
  .tok{display:flex;flex-direction:column;gap:6px;margin-top:8px;padding:10px 12px;border:1px solid var(--line);border-radius:8px;background:var(--panel);color:var(--fg)}
  .tok p{margin:0;font-size:.82rem;line-height:1.55}
  .tok .note{color:var(--muted);font-size:.76rem}
  .tok code{font-family:var(--font-mono);font-size:.78rem}
  .tok a{color:var(--accent)}
  .row{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
  .row .input{flex:1 1 240px;font-family:var(--font-mono)}
  .row label{display:flex;gap:4px;align-items:center}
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
