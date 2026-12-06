<!--
  資料來源（一行）：讓使用者知道畫面上的資料從哪來、需不需要連網。
   - 內建模型：資料已預先準備好（config 快照 + GitHub Actions 算好的 trace），不需要連網或 token
   - 從 Hugging Face 讀：config + 權重檔 header；有用 token 時顯示並可移除
  repo 有好幾個權重版本（不同子資料夾）時可以切換。
  後面附上資料取自的 Hugging Face commit（點了可以到 HF 看那個版本的檔案）。
  讀取失敗的情況由 DataNotice / AuthPanel 處理。
-->
<script>
  import { app, loadModel, clearToken } from "../lib/app.svelte.js";
  import { INFO } from "../lib/presets.js";
  import { commitUrl } from "../lib/hf.js";
  const kind = $derived(app.loading || !app.spec ? null
    : app.configSrc === "preset" ? "preset"
    : app.configSrc === "hf" ? "hf" : null);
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
  <p class="src">
    <svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3 8.5l3 3 7-7" /></svg>
    {#if kind === "preset"}
      <span><b>內建模型</b>：資料已經預先準備好{app.trace.status === "ok" ? "（含實際 trace）" : ""}，不需要連網，也不需要 Hugging Face token。</span>
      <button type="button" class="link" onclick={() => loadModel(app.id)} title="改從 Hugging Face 讀最新的 config 和實際權重檔資訊">改讀 Hugging Face 最新版</button>
    {:else}
      <span><b>已從 Hugging Face 讀取</b> config{app.header ? " 和實際權重檔資訊" : ""}{paren ? `（${paren}）` : ""}。</span>
      {#if app.weightSets?.length > 1}
        <label class="ws" title="這個 repo 有好幾個資料夾各放一份權重（常見於不同量化版本），選一個來讀">權重版本
          <select value={app.weightDir} disabled={app.loading} onchange={e => loadModel(app.id, e.currentTarget.value)}>
            {#each app.weightSets as d}<option value={d}>{dirName(d)}</option>{/each}
          </select>
        </label>
      {/if}
    {/if}
    {#each commits as c}
      <span class="cm">{c.label} <a href={commitUrl(app.id, c.sha)} target="_blank" rel="noopener" class="mono" title={c.sha}>{c.sha.slice(0, 7)}</a>{#if c.date}<span class="d">（{c.dateLabel || "更新於"} {c.date.slice(0, 10)}）</span>{/if}</span>
    {/each}
    {#if kind === "hf"}
      {#if app.token}<span class="tk">使用你的 token <button type="button" class="link" onclick={clearToken}>移除</button></span>{/if}
    {/if}
  </p>
{/if}

<style>
  .src{margin:0;display:flex;flex-wrap:wrap;align-items:center;gap:4px 10px;font-size:.8rem;color:var(--muted)}
  .src b{color:var(--fg);font-weight:600}
  svg{width:14px;height:14px;fill:none;stroke:var(--ok);stroke-width:2;flex:none}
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
