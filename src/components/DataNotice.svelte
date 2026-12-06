<!--
  資料缺漏提示：沒有讀到 Hugging Face 的 safetensors header（或 config）時，列出哪些資料是推算的。
  用淡色的 Callout：一行摘要，細節收在「哪些資料受影響」裡。
-->
<script>
  import { app, loadModel } from "../lib/app.svelte.js";
  import Callout from "./Callout.svelte";

  const err = $derived(app.headerErr);
  const show = $derived(!!app.spec && err && err.kind !== "loading");
  const title = $derived(err?.kind === "preset" ? "目前是內建範例" : "沒有讀到實際權重");
  const dtype = $derived(app.inferredDtype);
</script>

{#if show}
  <Callout kind="warn" {title}>
    {#snippet children()}
      {err.text}{#if err.kind !== "preset"}。{/if}{#if app.configSrc === "fallback"}config 改用內建快照。{/if} 參數量、dtype 和 tensor 名稱是推算的。
    {/snippet}
    {#snippet actions()}
      {#if err.kind === "preset" || err.kind === "network"}
        <button class="btn sm" type="button" onclick={() => loadModel(app.id)}>{err.kind === "preset" ? "從 Hugging Face 讀取" : "重試"}</button>
      {/if}
    {/snippet}
    {#snippet detail()}
      <ul>
        <li><b>參數量</b>：由 config 和架構模板推算，沒辦法和實際檔案比對（模板漏掉的結構不會被發現）。</li>
        <li><b>dtype</b>：{dtype ? `依 config 的 torch_dtype 推定為 ${dtype}，表格裡標 *` : "config 沒寫 torch_dtype，所以權重表的 dtype 欄是空的"}；實際檔案可能是別的精度（例如量化版本）。</li>
        <li><b>Tensor 名稱與數量</b>：沿用 Transformers 常見的命名，實際檔案可能不同（例如 MoE expert 合併成一個 tensor）。</li>
        <li><b>檔案大小、分片數</b>：無法得知；大小以 dtype × 參數量估算。</li>
        {#if app.configSrc === "preset" || app.configSrc === "fallback"}<li><b>config.json</b>：用內建的快照，可能和 Hugging Face 上的最新版本不同。</li>{/if}
        {#if err.kind === "network"}<li>如果是在預覽頁面（例如 Claude 的 artifact）裡打開，外部連線會被擋；部署到自己的網站（例如 GitHub Pages）就可以讀取。</li>{/if}
        {#if err.kind === "http"}<li>Gated 模型請先到 Hugging Face 模型頁同意授權，再在上方「Hugging Face token」填入 token。</li>{/if}
      </ul>
    {/snippet}
  </Callout>
{/if}

<style>
  ul{margin:0;padding-left:18px;display:flex;flex-direction:column;gap:3px}
</style>
