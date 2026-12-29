<!-- 側欄：這個模型的重點整理。術語在文字裡直接標出來（hover / 點擊），完整解釋在術語百科。 -->
<script>
  import { app, openTerm } from "../lib/app.svelte.js";
  import { keyPoints, TOPICS } from "../lib/keypoints.js";
  import { pages, splitMany } from "../lib/pages.svelte.js";
  import RichText from "./RichText.svelte";

  const points = $derived.by(() => { try { return app.spec && app.graph ? keyPoints(app.spec, app.graph, app.cfg, app.tensors) : null; } catch (e) { console.error(e); return null; } });
  // 依主題 → 子分類分組；全部一起切術語，每個術語在整個側欄只標第一次（照顯示順序）
  const parts = $derived.by(() => {
    if (!points) return [];
    const tree = TOPICS.map(t => ({ ...t, groups: t.subs.map(([id, title]) => ({ id, title, items: points[t.id].filter(p => p.sub === id) })).filter(g => g.items.length) }))
      .filter(t => t.groups.length);
    const all = splitMany(tree.flatMap(t => t.groups.flatMap(g => g.items.map(p => p.text))));
    let i = 0;
    return tree.map(t => ({ ...t, groups: t.groups.map(g => ({ ...g, items: g.items.map(() => all[i++]) })) }));
  });
  const full = $derived(pages.views.full);
  const used = $derived(full ? full.TERMS.filter(t => full.applies(t, app.spec)) : []);
</script>

{#if parts.length}
  <aside class="notes" aria-label="重點整理">
    <h2>這個模型的重點</h2>
    {#each parts as t}
      <section class="topic">
        <h3>{t.title}</h3>
        {#each t.groups as g}
          <div class="sub">
            <h4>{g.title}</h4>
            <ul class="keys">{#each g.items as p}<li><RichText parts={p} /></li>{/each}</ul>
          </div>
        {/each}
      </section>
    {/each}
    {#if app.spec?.family === "qwen4"}<p class="note">說明依 Qwen3.8-Flash-Next 技術報告；數字由目前的 config 計算。</p>{/if}
    {#if used.length}<div class="used">
      <h3>用到的術語</h3>
      <div class="chips">{#each used as t}<button type="button" class="chip" onclick={() => openTerm(t.id)}>{t.abbr && t.abbr.length <= 6 ? t.abbr : t.name}</button>{/each}</div>
    </div>{/if}
  </aside>
{/if}

<style>
  .notes{background:var(--panel);border:1px solid var(--line);border-radius:var(--r-lg);padding:16px 20px;display:flex;flex-direction:column;gap:20px;min-width:0}
  @media (min-width:1180px){ .notes{position:sticky;top:16px;max-height:calc(100vh - 32px);overflow:auto;overscroll-behavior:contain} }
  h2{font-size:var(--fs-title);margin:0;font-weight:500}
  .topic{display:flex;flex-direction:column;gap:16px}
  /* 子分類：標題前一個小墨色方塊，內容往內縮，和上一組之間留比組內大的空白 */
  .sub{display:flex;flex-direction:column;gap:6px}
  h3{font-size:var(--fs-body);color:var(--fg);font-weight:500;margin:0;padding-bottom:6px;border-bottom:1px solid var(--line)}
  h4{font-size:var(--fs-ui);font-weight:500;margin:0;color:var(--fg);display:flex;align-items:center;gap:8px}
  h4::before{content:"";width:6px;height:6px;border-radius:var(--r-xs);background:var(--fg);flex:none}
  .keys{margin:0;padding:0 0 0 14px;color:color-mix(in srgb,var(--fg) 82%,var(--panel));list-style:none;font-size:var(--fs-ui);line-height:1.6;display:flex;flex-direction:column;gap:6px}
  .used{display:flex;flex-direction:column;gap:8px}
  .chips{display:flex;flex-wrap:wrap;gap:4px}
  .chip{cursor:pointer;font-family:var(--font-body);transition:border-color .12s}
  .chip:hover{border-color:var(--edge)}
</style>
