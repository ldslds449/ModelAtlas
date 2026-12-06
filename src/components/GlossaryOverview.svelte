<!-- 術語總覽：所有模型共用的術語表，每個術語一張 TermCard（和 drawer 相同內容） -->
<script>
  import { app } from "../lib/app.svelte.js";
  import { TERMS, CATEGORIES, applies } from "../lib/glossary.js";
  import TermCard from "./TermCard.svelte";
  import Toggle from "./Toggle.svelte";

  let q = $state(""), onlyThis = $state(false), panel = $state();
  const norm = s => s.toLowerCase();
  const list = $derived(TERMS.filter(t => {
    if (onlyThis && !applies(t, app.spec)) return false;
    if (!q.trim()) return true;
    const k = norm(q.trim());
    return [t.name, t.abbr, t.summary, t.plain, t.what, ...(t.uses || []), ...t.aliases].some(x => x && norm(x).includes(k));
  }));
  const groups = $derived(CATEGORIES.map(c => [c, list.filter(t => t.cat === c)]).filter(([, l]) => l.length));
  $effect(() => { if (app.overview && panel) panel.focus(); });
  const close = () => (app.overview = false);
  function jump(id){ panel.querySelector(`#term-${id}`)?.scrollIntoView({ block: "start", behavior: "smooth" }); }
</script>

<svelte:window onkeydown={e => { if (e.key === "Escape" && app.overview && !app.drawer) close(); }} />

{#if app.overview}
  <div class="scrim" onclick={close} aria-hidden="true"></div>
  <div class="ov" role="dialog" aria-modal="true" aria-labelledby="ov-title" tabindex="-1" bind:this={panel}>
    <div class="top">
      <h2 id="ov-title">術語總覽</h2>
      <input class="input" type="search" placeholder="搜尋術語、縮寫…" aria-label="搜尋術語" bind:value={q} />
      {#if app.spec}<Toggle bind:checked={onlyThis} label="只看目前模型用到的" />{/if}
      <button class="btn ghost sm close" type="button" onclick={close} aria-label="關閉">✕</button>
    </div>
    <nav class="toc" aria-label="術語目錄">
      {#each groups as [c, l]}
        <div><span class="c">{c}</span>{#each l as t}<button type="button" class="chip" class:used={applies(t, app.spec)} onclick={() => jump(t.id)}>{t.abbr && t.abbr.length <= 6 ? t.abbr : t.name}</button>{/each}</div>
      {/each}
    </nav>
    <p class="note">所有模型共用同一份解釋；「這個模型」區塊是用目前載入的 config 算出來的數值。內文裡加了虛線底線的字，滑鼠移過去可以看簡短說明，點一下打開完整說明。</p>
    {#each groups as [c, l]}
      <section>
        <h3 class="gh">{c}</h3>
        <div class="grid">
          {#each l as t (t.id)}<div class="card" id="term-{t.id}"><TermCard term={t} variant="full" headingLevel={4} /></div>{/each}
        </div>
      </section>
    {:else}
      <p class="note">沒有符合的術語。</p>
    {/each}
  </div>
{/if}

<style>
  .scrim{position:fixed;inset:0;background:#0004;z-index:45}
  .ov{position:fixed;z-index:46;inset:24px max(16px,calc(50vw - 640px));background:var(--bg);border:1px solid var(--line);border-radius:12px;overflow:auto;overscroll-behavior:contain;
    padding:0 20px 32px;display:flex;flex-direction:column;gap:12px;outline:none;box-shadow:0 10px 40px #0003}
  @media (max-width:700px){ .ov{inset:0;border-radius:0;padding:0 16px 24px} }
  .top{position:sticky;top:0;z-index:2;background:var(--bg);display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center;padding:14px 0 10px;border-bottom:1px solid var(--line)}
  h2{margin:0;font-size:1.1rem}
  .top .input{flex:1 1 200px;max-width:340px}
  .close{margin-left:auto}
  .toc{display:flex;flex-direction:column;gap:6px;font-size:.8rem}
  .toc div{display:flex;flex-wrap:wrap;gap:5px;align-items:center}
  .toc .c{color:var(--muted);min-width:9em;font-size:.76rem}
  .toc .chip{cursor:pointer;font-family:var(--font-body)}
  .toc .chip.used{border-color:var(--accent);color:var(--accent)}
  .gh{margin:8px 0 8px;font-size:.86rem;color:var(--muted);font-weight:600;letter-spacing:.02em}
  .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,400px),1fr));gap:12px;align-items:start}
  .card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px 14px;scroll-margin-top:70px}
</style>
