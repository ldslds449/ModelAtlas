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
      <input class="input" type="search" placeholder="搜尋術語、縮寫…" aria-label="搜尋術語" bind:value={q} />
      {#if app.spec}<Toggle bind:checked={onlyThis} label="只看目前模型用到的" />{/if}
      <button class="btn ghost sm close" type="button" onclick={close} aria-label="關閉">✕</button>
    </div>
    <nav class="toc" aria-label="術語目錄">
      {#each groups as [c, l]}
        <div class="tr" style:--cc="var(--{COLOR[c]})">
          <button type="button" class="c" onclick={() => jumpCat(ci(c))}><i class="sw"></i>{c}<span class="n">{l.length}</span></button>
          <div class="chips">{#each l as t}<button type="button" class="chip" class:used={applies(t, app.spec)} onclick={() => jump(t.id)}>{t.abbr && t.abbr.length <= 6 ? t.abbr : t.name}</button>{/each}</div>
        </div>
      {/each}
    </nav>
    <p class="note">所有模型共用同一份解釋；「這個模型」區塊是用目前載入的 config 算出來的數值。{#if app.spec}藍框的是目前模型用到的術語。{/if}內文裡加了虛線底線的字，滑鼠移過去可以看簡短說明，點一下打開完整說明。</p>
    {#each groups as [c, l]}
      <section class="sec" id="cat-{ci(c)}" style:--cc="var(--{COLOR[c]})" style:--top="{topH}px" aria-labelledby="cat-h-{ci(c)}">
        <h3 class="gh" id="cat-h-{ci(c)}"><i class="sw"></i>{c}<span class="n">{l.length} 個術語</span></h3>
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
  /* 背景：調暗 + 模糊，讓總覽和後面的頁面明確分開 */
  .scrim{position:fixed;inset:0;background:var(--ov-scrim);backdrop-filter:blur(6px) saturate(.7);z-index:45;animation:fade .15s ease-out}
  @keyframes fade{from{opacity:0}}
  .ov{position:fixed;z-index:46;inset:24px max(16px,calc(50vw - 640px));background:var(--bg);border:1px solid var(--line);border-radius:12px;overflow:auto;overscroll-behavior:contain;
    padding:0 20px 32px;display:flex;flex-direction:column;gap:12px;outline:none;box-shadow:0 24px 64px #0000004d,0 2px 8px #00000026}
  :global(:root){--ov-scrim:#0f172a8c}
  @media (prefers-color-scheme:dark){ :global(:root:not([data-theme="light"])){--ov-scrim:#000000b8} }
  :global(:root[data-theme="dark"]){--ov-scrim:#000000b8}
  @media (max-width:700px){ .ov{inset:0;border-radius:0;padding:0 16px 24px} }
  .top{position:sticky;top:0;z-index:3;background:var(--bg);display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center;padding:14px 0 10px;border-bottom:1px solid var(--line)}
  h2{margin:0;font-size:1.1rem}
  .top .input{flex:1 1 200px;max-width:340px}
  .close{margin-left:auto}

  /* 目錄：一個類別一列，類別名稱粗體 + 色塊，列和列之間有分隔線 */
  .toc{flex:none;display:flex;flex-direction:column;font-size:.8rem;border:1px solid var(--line);border-radius:10px;background:var(--panel);overflow:hidden}
  .tr{display:grid;grid-template-columns:15em minmax(0,1fr);gap:6px 12px;align-items:center;padding:7px 12px;border-left:4px solid var(--cc)}
  .tr + .tr{border-top:1px solid var(--line)}
  @media (max-width:700px){ .tr{grid-template-columns:minmax(0,1fr)} }
  .toc .c{all:unset;cursor:pointer;font-weight:700;font-size:.84rem;color:var(--fg);display:flex;align-items:center;gap:7px;white-space:nowrap}
  .toc .c:hover{color:var(--cc)}
  .toc .c:focus-visible{outline:2px solid var(--accent);border-radius:3px}
  .chips{display:flex;flex-wrap:wrap;gap:5px}
  .toc .chip{cursor:pointer;font-family:var(--font-body)}
  .toc .chip.used{border-color:var(--accent);color:var(--accent)}
  .sw{display:inline-block;width:10px;height:10px;border-radius:3px;background:var(--cc);flex:none}
  .n{font-weight:500;font-size:.72rem;color:var(--muted)}

  /* 類別區塊：粗的標題列（捲動時黏在搜尋列下面）+ 色條，區塊之間留大間距 */
  .sec{margin-top:18px}
  .gh{position:sticky;top:var(--top);z-index:2;margin:0 0 12px;padding:10px 12px;font-size:1.05rem;font-weight:700;color:var(--fg);display:flex;align-items:center;gap:10px;
    background:color-mix(in srgb,var(--cc) 12%,var(--bg));border-left:5px solid var(--cc);border-radius:0 8px 8px 0;box-shadow:0 1px 0 var(--line)}
  .gh .sw{width:12px;height:12px}
  .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,400px),1fr));gap:12px;align-items:start}
  .card{background:var(--panel);border:1px solid var(--line);border-top:3px solid var(--cc);border-radius:10px;padding:12px 14px;scroll-margin-top:calc(var(--top) + 60px)}
  .sec{scroll-margin-top:var(--top)}
</style>
