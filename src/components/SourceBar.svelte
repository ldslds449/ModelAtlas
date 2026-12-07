<!--
  資料來源（摘要卡右上角，一行）：目前用的是「內建資料」還是「Hugging Face」，說明放在 title。
  切換不在這裡：摘要卡的核對狀態旁邊有「用 Hugging Face 核對」／「改回內建資料」（同一件事只留一個入口）。
   - 內建資料：網站預先存好的 config + GitHub Actions 算好的 trace，不需要連網或 token
   - 即時讀取 Hugging Face：連到 huggingface.co 讀最新的 config + 實際權重檔的 header（tensor 名稱和形狀）；有用 token 時顯示並可移除
  repo 有好幾個權重版本（不同子資料夾，或不同量化的 GGUF 檔）時可以切換。
  後面附上資料取自的 Hugging Face commit（點了可以到 HF 看那個版本的檔案）。
  讀取失敗的情況由 DataNotice / AuthPanel 處理。
-->
<script>
  import { app, loadModel, clearToken } from "../lib/app.svelte.js";
  import { INFO } from "../lib/presets.js";
  import { commitUrl } from "../lib/hf.js";
  const kind = $derived(app.loading || !app.spec ? null
    : app.configSrc === "preset" ? "preset"
    : app.configSrc === "hf" ? "hf" : app.configSrc === "local" ? "local" : null);
  const gguf = $derived(!!app.header?.gguf);
  const paren = $derived([gguf ? "GGUF" : app.weightDir && `${app.weightDir}/ 資料夾`, app.header?.shards > 1 && `${app.header.shards} 個分片`].filter(Boolean).join("，"));
  // 每個 commit：{label, sha, date?}。內建模型：config 快照（有記錄時）和 trace 各自的 commit
  const commits = $derived.by(() => {
    if (kind === "hf") return app.repo ? [{ label: "Hugging Face commit", short: "commit", sha: app.repo.sha, date: app.repo.lastModified }] : [];
    if (kind !== "preset") return [];
    const snap = INFO[app.id]?.revision, tr = app.trace.status === "ok" ? app.trace.g?.revision : null;
    if (snap && tr && snap === tr) return [{ label: "config 和 trace 都取自 commit", short: "commit", sha: snap }];
    return [...(snap ? [{ label: "config 快照取自 commit", short: "config", sha: snap }] : []),
            ...(tr ? [{ label: "trace 取自 commit", short: "trace", sha: tr, date: app.trace.g.traced_at, dateLabel: "trace 於" }] : [])];
  });
</script>

{#if kind}
  <div class="src">
    <span class="one" title={kind === "preset" ? "網站預先存好的 config 和 trace，不用連網" : kind === "local" ? "在瀏覽器裡讀本機檔案開頭的 header，檔案沒有上傳" : "從 huggingface.co 讀的最新 config 和實際權重檔的 header"}>{kind === "preset" ? "來自內建資料" : kind === "local" ? "來自本機檔案" : "來自 Hugging Face"}</span>
    {#if (kind === "hf" || kind === "local") && paren}<span>{paren}</span>{/if}
    {#if kind === "hf" && app.weightSets?.length > 1}
      <label class="ws" title="這個 repo 有好幾份權重（不同資料夾或不同量化的 GGUF 檔），選一個來讀">權重版本
        <select value={app.weightDir} disabled={app.loading} onchange={e => loadModel(app.id, e.currentTarget.value)}>
          {#each app.weightSets as w}<option value={w.key}>{w.label}</option>{/each}
        </select>
      </label>
    {/if}
    {#each commits as c}
      <span class="cm" title="{c.label} {c.sha}{c.date ? `（${c.dateLabel || "更新於"} ${c.date.slice(0, 10)}）` : ""}">{c.short} <a href={commitUrl(app.id, c.sha)} target="_blank" rel="noopener" class="mono">{c.sha.slice(0, 7)}</a></span>
    {/each}
    {#if kind === "hf" && app.token}<span class="tk">使用你的 token · <button type="button" class="link" onclick={clearToken}>移除</button></span>{/if}
  </div>
{/if}

<style>
  .src{display:flex;flex-wrap:wrap;align-items:center;gap:4px 12px;font-size:var(--fs-label);color:var(--muted)}
  .one{font-size:var(--fs-label);color:var(--muted)}
  .cm{white-space:nowrap}
  .cm a{color:var(--fg);font-size:var(--fs-label);text-decoration:underline;text-decoration-color:var(--line);text-underline-offset:3px}
  @media (pointer:coarse){ .cm a{display:inline-block;padding-block:10px;margin-block:-10px} }
  .cm a:hover{text-decoration-color:currentColor}
  .ws{display:inline-flex;align-items:center;gap:6px}
  .ws select{font:inherit;font-size:var(--fs-label);padding:1px 4px;border:1px solid var(--line);border-radius:var(--r-sm);background:var(--panel);color:var(--fg)}
  .link{all:unset;cursor:pointer;color:var(--fg);text-decoration:underline;text-underline-offset:3px}
  .link:focus-visible{outline:2px solid var(--accent);border-radius:var(--r-sm)}
</style>
