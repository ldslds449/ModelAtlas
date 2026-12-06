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
  function jumpCat(i){ panel.querySelector(`#cat-${i}`)?.scrollIntoView({ block: "start", behavior: "smooth" }); }
  // 每個類別一個顏色（和計算圖方塊的顏色一致），讓類別的界線一眼看得出來
  const COLOR = { "Attention 與序列混合": "attn", "位置編碼": "rope", "FFN 與 MoE": "mlp", "Residual 與 Norm": "norm",
    "Embedding 與輸出": "emb", "多模態": "sh", "訓練與推論": "fg" };
  const ci = c => CATEGORIES.indexOf(c);
  // 開著的時候鎖住背後頁面的捲動
  $effect(() => {
    if (!app.overview) return;
    const el = document.documentElement, prev = el.style.overflow;
    el.style.overflow = "hidden";
    return () => { el.style.overflow = prev; };
  });
  let topH = $state(60);
</script>

<svelte:window onkeydown={e => { if (e.key === "Escape" && app.overview && !app.drawer) close(); }} />

{#if app.overview}
  <div class="scrim" onclick={close} aria-hidden="true"></div>
  <div class="ov" role="dialog" aria-modal="true" aria-labelledby="ov-title" tabindex="-1" bind:this={panel}>
    <div class="top" bind:clientHeight={topH}>
      <h2 id="ov-title">術語總覽</h2>
      <input class="input" type="search" placeholder="搜尋術語" aria-label="搜尋術語" bind:value={q} />
      {#if app.spec}<Toggle bind:checked={onlyThis} label="只看目前模型用到的" />{/if}
      <button class="btn ghost sm close" type="button" onclick={close} aria-label="關閉"><svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 4l8 8M12 4l-8 8" /></svg></button>
    </div>
    <nav class="toc" aria-label="術語目錄">
      {#each groups as [c, l]}
        <div class="tr" style:--cc="var(--{COLOR[c]})">
          <button type="button" class="c" onclick={() => jumpCat(ci(c))}><i class="sw"></i>{c}<span class="n">{l.length}</span></button>
          <div class="chips">{#each l as t}<button type="button" class="chip" class:used={applies(t, app.spec)} title={applies(t, app.spec) ? "目前的模型用到" : undefined} onclick={() => jump(t.id)}>{t.abbr && t.abbr.length <= 6 ? t.abbr : t.name}</button>{/each}</div>
        </div>
      {/each}
    </nav>
    {#each groups as [c, l]}
      <section class="sec" id="cat-{ci(c)}" style:--cc="var(--{COLOR[c]})" style:--top="{topH}px" aria-labelledby="cat-h-{ci(c)}">
        <h3 class="gh" id="cat-h-{ci(c)}"><i class="sw"></i>{c}<span class="n">{l.length}</span></h3>
        <div class="grid">
          {#each l as t (t.id)}<div class="card" id="term-{t.id}"><TermCard term={t} variant="full" headingLevel={4} showCat={false} /></div>{/each}
        </div>
      </section>
    {:else}
      <p class="note">沒有符合的術語。</p>
    {/each}
  </div>
{/if}

<style>
  .scrim{position:fixed;inset:0;background:var(--ov-scrim);z-index:45;animation:fade .15s ease-out}
  @keyframes fade{from{opacity:0}}
  .ov{position:fixed;z-index:46;inset:24px max(16px,calc(50vw - 640px));background:var(--bg);border:1px solid var(--line);border-radius:var(--r-lg);overflow:auto;overscroll-behavior:contain;
    padding:0 24px 32px;display:flex;flex-direction:column;gap:16px;outline:none;box-shadow:0 1px 2px #0000001a,0 24px 48px #00000033}
  :global(:root){--ov-scrim:#1f1d1a66}
  @media (prefers-color-scheme:dark){ :global(:root:not([data-theme="light"])){--ov-scrim:#000000b8} }
  :global(:root[data-theme="dark"]){--ov-scrim:#000000b8}
  @media (max-width:700px){ .ov{inset:0;border-radius:0;padding:0 16px 24px} }
  .top{position:sticky;top:0;z-index:3;background:var(--bg);display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center;padding:16px 0 12px;border-bottom:1px solid var(--line)}
  h2{margin:0;font-size:var(--fs-body);font-weight:500}
  .top .input{flex:1 1 200px;max-width:320px}
  .close{margin-left:auto}

  /* 目錄：一個類別一列 */
  .toc{flex:none;display:flex;flex-direction:column;font-size:var(--fs-label);border:1px solid var(--line);border-radius:var(--r-lg);background:var(--panel);overflow:hidden}
  .tr{display:grid;grid-template-columns:14em minmax(0,1fr);gap:8px 12px;align-items:center;padding:8px 12px}
  .tr + .tr{border-top:1px solid var(--line)}
  @media (max-width:700px){ .tr{grid-template-columns:minmax(0,1fr)} }
  .toc .c{all:unset;cursor:pointer;font-weight:500;font-size:var(--fs-label);color:var(--fg);display:flex;align-items:center;gap:8px;white-space:nowrap}
  .toc .c:hover{text-decoration:underline;text-underline-offset:3px}
  .toc .c:focus-visible{outline:2px solid var(--accent);border-radius:var(--r-sm)}
  .chips{display:flex;flex-wrap:wrap;gap:4px;min-width:0}
  .toc .chip{white-space:normal;overflow-wrap:anywhere;text-align:left;max-width:100%}
  .close svg{width:16px;height:16px;fill:none;stroke:currentColor;stroke-width:1.5;stroke-linecap:round;display:block}
  /* 窄螢幕：標題和關閉鈕固定在第一行，搜尋框整行，切換開關在下面 */
  @media (max-width:700px){
    .top .close{order:2;margin-left:auto}
    .top .input{order:3;flex-basis:100%;max-width:none}
    .top :global(.tg){order:4}
  }
  .toc .chip{cursor:pointer;font-family:var(--font-body);color:var(--muted);background:var(--panel)}
  .toc .chip:hover{border-color:var(--edge);color:var(--fg)}
  .toc .chip.used{color:var(--fg);border-color:var(--edge);background:var(--bg)}
  .sw{display:inline-block;width:8px;height:8px;border-radius:var(--r-xs);background:var(--cc);flex:none}
  .n{font-weight:400;font-size:var(--fs-meta);color:var(--muted);font-family:var(--font-mono)}

  /* 類別區塊：標題列捲動時黏在搜尋列下面 */
  .sec{margin-top:16px}
  .gh{position:sticky;top:var(--top);z-index:2;margin:0 0 12px;padding:10px 0;font-size:var(--fs-body);font-weight:500;color:var(--fg);display:flex;align-items:center;gap:8px;
    background:var(--bg);border-bottom:1px solid var(--line)}
  .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,400px),1fr));gap:12px;align-items:start}
  .card{background:var(--panel);border:1px solid var(--line);border-radius:var(--r-lg);padding:16px 20px;scroll-margin-top:calc(var(--top) + 60px)}
  .sec{scroll-margin-top:var(--top)}
</style>
