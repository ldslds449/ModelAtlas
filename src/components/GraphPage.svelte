<!-- 模型計算圖頁：摘要卡 + 計算圖／權重／Trace，和側欄的重點。模型選單和提示訊息在 App.svelte -->
<script>
  import { app } from "../lib/app.svelte.js";
  import { INFO } from "../lib/presets.js";
  import PageLoading from "./PageLoading.svelte";
  import SummaryCard from "./SummaryCard.svelte";
  import NotesPanel from "./NotesPanel.svelte";
  import Tabs from "./Tabs.svelte";
  import GraphView from "./GraphView.svelte";
  import TensorTable from "./TensorTable.svelte";
  import TraceView from "./TraceView.svelte";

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
</script>

<main class="content">
{#if draft}
  <section class="draft">
    <h2>{draft.title}</h2>
    <p>{draft.caption}</p>
    <p class="draft-source">架構參考圖，呈現主要算子與資料流。{#if INFO[app.id]?.sources?.[0]} <a href={INFO[app.id].sources[0]} target="_blank" rel="noopener noreferrer">原始資料</a>{/if}</p>
  </section>
{:else if app.spec}<SummaryCard />
{:else if app.loading}<PageLoading name="graph" />{/if}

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

<style>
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
    /* 計算圖是一條直的流程，用不到很寬；多出來的寬度給側欄的說明 */
    .work{grid-template-columns:minmax(0,1fr) clamp(380px,36vw,520px)}
    .draft-work{grid-template-columns:minmax(0,1fr)}
    .main{grid-column:1;grid-row:1}
    .work > :global(.notes){grid-column:2;grid-row:1}
  }
</style>
