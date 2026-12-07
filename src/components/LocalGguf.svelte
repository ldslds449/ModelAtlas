<!--
  開啟本機的 GGUF 檔：按鈕選檔，或把檔案拖進頁面任何地方。
  只在瀏覽器裡讀檔案開頭的 header（tensor 清單和 metadata），不會上傳；分片的模型要一次選全部分片。
-->
<script>
  import { app, loadLocalGguf } from "../lib/app.svelte.js";
  let input = $state(), drag = $state(0);
  const hasFiles = e => [...(e.dataTransfer?.types || [])].includes("Files");
  function pick(files) { if (files?.length) loadLocalGguf(files); }
</script>

<svelte:window
  ondragenter={e => { if (hasFiles(e)) { e.preventDefault(); drag++; } }}
  ondragleave={e => { if (hasFiles(e)) drag = Math.max(0, drag - 1); }}
  ondragover={e => { if (hasFiles(e)) e.preventDefault(); }}
  ondrop={e => { if (!hasFiles(e)) return; e.preventDefault(); drag = 0; pick(e.dataTransfer.files); }} />

<button class="btn" type="button" disabled={app.loading} onclick={() => input.click()}
  title="讀本機的 .gguf 檔（也可以直接拖進頁面）。只讀檔案開頭的 header，不會上傳；分片的模型要一次選全部分片">本機 GGUF</button>
<input bind:this={input} type="file" accept=".gguf" multiple hidden onchange={e => { pick(e.currentTarget.files); e.currentTarget.value = ""; }} />

{#if drag > 0}
  <div class="drop" aria-hidden="true">
    <div class="box">
      <b>放開以讀取 GGUF 檔</b>
      <span>只在瀏覽器裡讀檔案開頭的 header，不會上傳。分片的模型請一次拖進全部分片。</span>
    </div>
  </div>
{/if}

<style>
  .drop{position:fixed;inset:0;z-index:50;display:grid;place-items:center;background:color-mix(in srgb, var(--bg) 80%, transparent);pointer-events:none}
  .box{display:flex;flex-direction:column;gap:6px;max-width:360px;padding:20px 24px;border:2px dashed var(--accent);border-radius:var(--r);background:var(--panel);text-align:center}
  .box span{color:var(--muted);font-size:var(--fs-label)}
</style>
