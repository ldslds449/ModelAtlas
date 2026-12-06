<!--
  讀取 Hugging Face 遇到 401 / 403 時出現。三種情況：
   - 已經用內建 config 畫出圖（gated 的內建模型），或只有權重檔需要授權：縮成一行，點了才展開貼 token 的步驟
   - 什麼都沒畫出來、HTTP 401：Hugging Face 對「不存在」和「gated／私人」回一樣的錯誤，所以先懷疑名稱打錯，列出相近的模型；貼 token 的步驟收在下面
   - HTTP 403：模型存在但這個帳號沒有權限（通常是還沒在模型頁同意授權），直接顯示步驟
-->
<script>
  import { app, loadModel, loadPreset, saveToken, clearToken, nearModels, goBack } from "../lib/app.svelte.js";
  import { INFO } from "../lib/presets.js";
  import { searchModels } from "../lib/hf.js";

  const a = $derived(app.needAuth);
  const hadToken = $derived(!!app.token.trim());
  let draft = $state("");
  let tried = $state(false);      // 這次是用 token 讀的（失敗代表 token 沒有權限）
  let open = $state(false);
  $effect(() => { if (a) { draft = app.token; tried = hadToken; open = false; } });

  /** 已經有東西可以看：內建 config 畫出的圖，或只缺權重檔 */
  const partial = $derived(!!a && (!!app.spec || a.what === "weights"));
  /** 什麼都沒有、HTTP 401：可能只是名稱打錯 */
  const missing = $derived(!!a && !partial && a.status === 401);

  // 相近的模型：內建清單裡名稱重疊的 + Hugging Face 搜尋結果
  let hfHits = $state.raw([]);
  const local = $derived(missing ? nearModels(app.id) : []);
  $effect(() => {
    if (!missing) { hfHits = []; return; }
    const id = app.id, q = id.split("/").pop();
    const ctrl = new AbortController();
    searchModels(q, ctrl.signal).then(r => { if (app.id === id) hfHits = r.map(m => m.id).filter(x => x !== id); }).catch(() => {});
    return () => ctrl.abort();
  });
  const similar = $derived([...new Set([...local, ...hfHits])].slice(0, 6));
  const go = id => (INFO[id] ? loadPreset(id) : loadModel(id));

  function submit(e) {
    e.preventDefault();
    if (!draft.trim()) return;
    app.token = draft.trim(); saveToken();
    loadModel(app.id);
  }
</script>

{#snippet steps()}
  {#if tried}
    <p class="bad">目前的 token 沒有權限讀這個模型。請確認已經在模型頁同意授權，而且 token 是你這個帳號建立的。</p>
  {/if}
  <ol>
    <li>登入 Hugging Face，打開 <a href="https://huggingface.co/{app.id}" target="_blank" rel="noopener">模型頁</a>，按同意授權（gated 模型才需要，通常幾分鐘內通過）。</li>
    <li>到 <a href="https://huggingface.co/settings/tokens" target="_blank" rel="noopener">Access Tokens</a> 建立一個 Read 權限的 token。</li>
    <li>
      貼上 token：
      <form class="row" onsubmit={submit}>
        <input class="input" type="password" placeholder="hf_…" aria-label="Hugging Face token" autocomplete="off" bind:value={draft} />
        <button class="btn" type="submit" disabled={!draft.trim() || app.loading}>{app.loading ? "讀取中…" : "用這個 token 讀取"}</button>
      </form>
      <label class="rem"><input type="checkbox" bind:checked={app.remember} onchange={saveToken} /> 記在這個瀏覽器（下次不用再貼）</label>
    </li>
  </ol>
  <p class="note">token 只會放在送往 huggingface.co 的請求裡，不會送到其他地方。{#if hadToken}<button type="button" class="link" onclick={clearToken}>移除已存的 token</button>{/if}</p>
{/snippet}

{#if a && partial}
  <section class="auth slim" aria-label="Hugging Face 授權">
    <div class="line">
      <span>
        {#if a.what === "config"}<code>{app.id}</code> 是 gated 模型，目前的圖和數字用內建的 config。
        {:else}這個模型的權重檔需要 Hugging Face 授權，參數量和 tensor 名稱是推算的。{/if}
      </span>
      <button type="button" class="link" aria-expanded={open} onclick={() => (open = !open)}>{open ? "收起" : "貼 token 讀取實際檔案"}</button>
    </div>
    {#if open}{@render steps()}{/if}
  </section>
{:else if a}
  <section class="auth" aria-labelledby="auth-h">
    {#if missing}
      <h2 id="auth-h">找不到 <code>{app.id}</code>，或它需要授權</h2>
      <p class="lead">Hugging Face 對不存在的模型和 gated／私人模型回同樣的錯誤（HTTP 401），先確認名稱有沒有打錯。{#if app.back}<button type="button" class="link back" onclick={goBack}>回到 {app.back.id}</button>{/if}</p>
      {#if similar.length}
        <div class="sim">
          <span class="note">相近的模型</span>
          <div class="chips">{#each similar as id}<button type="button" class="chip" onclick={() => go(id)}>{id}</button>{/each}</div>
        </div>
      {/if}
      <details open={tried}>
        <summary>名稱沒錯，這是 gated 或私人模型</summary>
        <div class="inner">{@render steps()}</div>
      </details>
    {:else}
      <h2 id="auth-h">這個模型需要 Hugging Face 授權</h2>
      <p class="lead"><code>{app.id}</code> 是 gated 或私人模型，要用你自己的 Hugging Face 帳號才能讀取它的 config.json。{#if app.back}<button type="button" class="link back" onclick={goBack}>回到 {app.back.id}</button>{/if}</p>
      {@render steps()}
    {/if}
  </section>
{/if}

<style>
  .auth{border:1px solid var(--line);border-radius:var(--r-lg);background:var(--panel);padding:12px 16px;display:flex;flex-direction:column;gap:8px;font-size:var(--fs-ui)}
  .slim{padding:8px 12px;font-size:var(--fs-label);color:var(--muted)}
  .line{display:flex;flex-wrap:wrap;gap:4px 12px;align-items:baseline}
  h2{margin:0;font-size:var(--fs-body);font-weight:500}
  p{margin:0;line-height:1.55}
  code{font-family:var(--font-mono);font-size:var(--fs-label);color:var(--fg)}
  a{color:var(--fg);text-underline-offset:3px}
  .bad{color:var(--warn)}
  ol{margin:0;padding-left:20px;display:flex;flex-direction:column;gap:6px;line-height:1.55;color:var(--fg)}
  .row{display:flex;flex-wrap:wrap;gap:8px;margin-top:4px}
  .row .input{flex:1 1 220px;font-family:var(--font-mono)}
  .rem{display:flex;gap:6px;align-items:center;margin-top:4px;color:var(--muted);font-size:var(--fs-label)}
  .note{color:var(--muted);font-size:var(--fs-label)}
  .link{all:unset;cursor:pointer;color:var(--fg);text-decoration:underline;text-decoration-color:var(--line);text-underline-offset:3px}
  .link:hover{text-decoration-color:currentColor}
  .link:focus-visible{outline:2px solid var(--accent);border-radius:var(--r-sm)}
  .note .link,.back{margin-left:8px}
  .sim{display:flex;flex-direction:column;gap:4px}
  .chips{display:flex;flex-wrap:wrap;gap:4px}
  .chip{cursor:pointer;overflow-wrap:anywhere;white-space:normal;text-align:left}
  .chip:hover{border-color:var(--edge)}
  details{border-top:1px solid var(--line);padding-top:8px}
  summary{cursor:pointer;color:var(--muted);width:fit-content}
  summary:hover{color:var(--fg)}
  .inner{display:flex;flex-direction:column;gap:8px;padding-top:8px}
</style>
