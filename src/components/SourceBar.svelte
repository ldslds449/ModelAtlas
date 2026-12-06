<!--
  資料來源（一行）：「資料來源 [內建資料 | 即時讀取 Hugging Face]」二選一的切換，後面一句話說明目前的資料是什麼。
   - 內建資料：網站預先存好的 config + GitHub Actions 算好的 trace，不需要連網或 token
   - 即時讀取 Hugging Face：連到 huggingface.co 讀最新的 config + 實際權重檔的 header（tensor 名稱和形狀）；有用 token 時顯示並可移除
     切換前先試連線（switchToHf），連不到就留在內建資料，旁邊說明原因
  不是內建的模型只有 Hugging Face 一種來源，不顯示切換。
  repo 有好幾個權重版本（不同子資料夾）時可以切換。
  後面附上資料取自的 Hugging Face commit（點了可以到 HF 看那個版本的檔案）。
  讀取失敗的情況由 DataNotice / AuthPanel 處理。
-->
<script>
  import { app, loadModel, loadPreset, switchToHf, clearToken } from "../lib/app.svelte.js";
  import { INFO } from "../lib/presets.js";
  import { commitUrl } from "../lib/hf.js";
  const kind = $derived(app.loading || !app.spec ? null
    : app.configSrc === "preset" ? "preset"
    : app.configSrc === "hf" ? "hf" : null);
  const hasPreset = $derived(!!INFO[app.id]);
  const paren = $derived([app.weightDir && `${app.weightDir}/ 資料夾`, app.header?.shards > 1 && `${app.header.shards} 個分片`].filter(Boolean).join("，"));
  const dirName = d => d ? d + "/" : "根目錄";
  // 每個 commit：{label, sha, date?}。內建模型：config 快照（有記錄時）和 trace 各自的 commit
  const commits = $derived.by(() => {
    if (kind === "hf") return app.repo ? [{ label: "commit", sha: app.repo.sha, date: app.repo.lastModified }] : [];
    if (kind !== "preset") return [];
    const snap = INFO[app.id]?.revision, tr = app.trace.status === "ok" ? app.trace.g?.revision : null;
    if (snap && tr && snap === tr) return [{ label: "config 和 trace 都取自 commit", sha: snap }];
    return [...(snap ? [{ label: "config 快照取自 commit", sha: snap }] : []),
            ...(tr ? [{ label: "trace 取自 commit", sha: tr, date: app.trace.g.traced_at, dateLabel: "trace 於" }] : [])];
  });
</script>

{#if kind}
  <div class="src">
    <span class="gl">資料來源</span>
    {#if hasPreset}
      <div class="sw" role="radiogroup" aria-label="資料來源">
        <button type="button" role="radio" aria-checked={kind === "preset"} title="網站預先存好的 config 和 trace，不用連網" onclick={() => kind !== "preset" && loadPreset(app.id)}>內建資料</button>
        <button type="button" role="radio" aria-checked={kind === "hf"} disabled={app.hfCheck === "checking"}
          title="連到 huggingface.co，讀這個模型最新的 config，以及實際權重檔裡每個 tensor 的名稱和形狀（用來核對網站的推算）"
          onclick={() => kind !== "hf" && switchToHf(app.id)}>{app.hfCheck === "checking" ? "連線中…" : "即時讀取 Hugging Face"}</button>
      </div>
    {:else}
      <span class="one">Hugging Face</span>
    {/if}
    <span class="desc">
      {#if kind === "preset"}
        {#if app.hfCheck === "fail"}
          <span class="fail" role="status">連不到 huggingface.co，所以還是用內建資料。（Claude 的預覽頁面會擋外部連線；在 GitHub Pages 上就能讀。）</span>
        {:else}
          網站預先存好的 config{app.trace.status === "ok" ? " 和實際 trace" : ""}，不用連網。{#if hasPreset}想核對最新版本，可以改成即時讀取：會抓最新的 config 和實際權重檔的 tensor 清單。{/if}
        {/if}
      {:else}
        剛從 Hugging Face 讀取的 config{app.header ? " 和實際權重檔資訊" : ""}{paren ? `（${paren}）` : ""}。
      {/if}
    </span>
    {#if kind === "hf" && app.weightSets?.length > 1}
      <label class="ws" title="這個 repo 有好幾個資料夾各放一份權重（常見於不同量化版本），選一個來讀">權重版本
        <select value={app.weightDir} disabled={app.loading} onchange={e => loadModel(app.id, e.currentTarget.value)}>
          {#each app.weightSets as d}<option value={d}>{dirName(d)}</option>{/each}
        </select>
      </label>
    {/if}
    {#each commits as c}
      <span class="cm">{c.label} <a href={commitUrl(app.id, c.sha)} target="_blank" rel="noopener" class="mono" title={c.sha}>{c.sha.slice(0, 7)}</a>{#if c.date}<span class="d">（{c.dateLabel || "更新於"} {c.date.slice(0, 10)}）</span>{/if}</span>
    {/each}
    {#if kind === "hf" && app.token}<span class="tk">使用你的 token <button type="button" class="link" onclick={clearToken}>移除</button></span>{/if}
  </div>
{/if}

<style>
  .src{display:flex;flex-wrap:wrap;align-items:center;gap:4px 10px;font-size:.8rem;color:var(--muted)}
  .gl{font-size:.74rem;font-weight:600;color:var(--muted)}
  .sw{display:inline-flex;border:1px solid var(--line);border-radius:7px;overflow:hidden;background:var(--panel)}
  .sw button{all:unset;cursor:pointer;padding:2px 11px;font-size:.78rem;color:var(--muted);white-space:nowrap}
  .sw button + button{border-left:1px solid var(--line)}
  .sw button:hover{color:var(--fg)}
  .sw button:disabled{cursor:progress;color:var(--fg)}
  .sw button[aria-checked=true]{background:var(--accent);color:var(--accent-fg);font-weight:600;cursor:default}
  .sw button:focus-visible{outline:2px solid var(--accent);outline-offset:-2px}
  .one{border:1px solid var(--line);border-radius:7px;padding:1px 10px;font-size:.78rem;color:var(--fg);background:var(--panel)}
  .desc{color:var(--muted)}
  .fail{color:var(--warn)}
  .cm{white-space:nowrap}
  .cm a{color:var(--accent);text-decoration:none;font-size:.76rem}
  .cm a:hover{text-decoration:underline}
  .d{color:var(--muted)}
  .ws{display:inline-flex;align-items:center;gap:6px}
  .ws select{font:inherit;font-size:.78rem;padding:1px 4px;border:1px solid var(--line);border-radius:5px;background:var(--panel);color:var(--fg)}
  .tk{border:1px solid var(--line);border-radius:10px;padding:0 8px}
  .link{all:unset;cursor:pointer;color:var(--accent)}
  .link:hover{text-decoration:underline}
  .link:focus-visible{outline:2px solid var(--accent);border-radius:3px}
</style>
