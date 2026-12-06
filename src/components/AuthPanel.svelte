<!--
  只在需要時出現：讀取 Hugging Face 時遇到 401 / 403（gated 或私人模型）。
  一步一步說明怎麼取得授權，token 直接在這裡貼上、重新讀取。
-->
<script>
  import { app, loadModel, saveToken, clearToken } from "../lib/app.svelte.js";

  const a = $derived(app.needAuth);
  const hadToken = $derived(!!app.token.trim());
  let draft = $state("");
  let tried = $state(false);      // 這次是用 token 讀的（失敗代表 token 沒有權限）
  $effect(() => { if (a) { draft = app.token; tried = hadToken; } });

  function submit(e) {
    e.preventDefault();
    if (!draft.trim()) return;
    app.token = draft.trim(); saveToken();
    loadModel(app.id);
  }
</script>

{#if a}
  <section class="auth" aria-labelledby="auth-h">
    <h2 id="auth-h">這個模型需要 Hugging Face 授權</h2>
    <p class="lead">
      <code>{app.id}</code> 是 gated 或私人模型，要用你自己的 Hugging Face 帳號才能讀取{a.what === "config" ? "它的 config.json" : "權重檔資訊（下面的圖是用內建的 config 畫的）"}。
    </p>
    {#if tried}
      <p class="bad">目前的 token 沒有權限讀這個模型。請確認已經在模型頁同意授權，而且 token 是你這個帳號建立的。</p>
    {/if}
    <ol>
      <li>登入 Hugging Face，打開 <a href="https://huggingface.co/{app.id}" target="_blank" rel="noopener">模型頁</a>，按同意授權（gated 模型才需要，通常幾分鐘內通過）。</li>
      <li>到 <a href="https://huggingface.co/settings/tokens" target="_blank" rel="noopener">Access Tokens</a> 建立一個 <b>Read</b> 權限的 token。</li>
      <li>
        貼上 token：
        <form class="row" onsubmit={submit}>
          <input class="input" type="password" placeholder="hf_…" aria-label="Hugging Face token" autocomplete="off" bind:value={draft} />
          <button class="btn primary" type="submit" disabled={!draft.trim() || app.loading}>{app.loading ? "讀取中…" : "用這個 token 讀取"}</button>
        </form>
        <label class="rem"><input type="checkbox" bind:checked={app.remember} onchange={saveToken} /> 記在這個瀏覽器（下次不用再貼）</label>
      </li>
    </ol>
    <p class="note">token 只會放在送往 huggingface.co 的請求裡，不會送到其他地方。{#if hadToken}<button type="button" class="link" onclick={clearToken}>移除已存的 token</button>{/if}</p>
  </section>
{/if}

<style>
  .auth{border:1px solid var(--line);border-left:3px solid var(--accent);border-radius:8px;background:var(--panel);padding:12px 14px;display:flex;flex-direction:column;gap:8px;font-size:.85rem}
  h2{margin:0;font-size:.95rem}
  p{margin:0;line-height:1.55}
  code{font-family:var(--font-mono);font-size:.8rem}
  a,.link{color:var(--accent)}
  .bad{color:var(--warn)}
  ol{margin:0;padding-left:20px;display:flex;flex-direction:column;gap:6px;line-height:1.55}
  .row{display:flex;flex-wrap:wrap;gap:8px;margin-top:4px}
  .row .input{flex:1 1 220px;font-family:var(--font-mono)}
  .rem{display:flex;gap:5px;align-items:center;margin-top:4px;color:var(--muted);font-size:.8rem}
  .note{color:var(--muted);font-size:.76rem}
  .link{all:unset;cursor:pointer;color:var(--accent);margin-left:6px}
  .link:hover{text-decoration:underline}
</style>
