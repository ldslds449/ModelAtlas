<!-- 側欄：這個模型的重點整理。術語在文字裡直接標出來（hover / 點擊），完整解釋在術語總覽。 -->
<script>
  import { app, openTerm } from "../lib/app.svelte.js";
  import { keyPoints, TOPICS } from "../lib/keypoints.js";
  import { TERMS, applies, splitMany } from "../lib/glossary.js";
  import RichText from "./RichText.svelte";

  const points = $derived.by(() => { try { return app.spec && app.graph ? keyPoints(app.spec, app.graph, app.cfg) : null; } catch (e) { console.error(e); return null; } });
  // 依主題 → 子分類分組；全部一起切術語，每個術語在整個側欄只標第一次（照顯示順序）
  const parts = $derived.by(() => {
    if (!points) return [];
    const tree = TOPICS.map(t => ({ ...t, groups: t.subs.map(([id, title]) => ({ id, title, items: points[t.id].filter(p => p.sub === id) })).filter(g => g.items.length) }))
      .filter(t => t.groups.length);
    const all = splitMany(tree.flatMap(t => t.groups.flatMap(g => g.items.map(p => p.text))));
    let i = 0;
    return tree.map(t => ({ ...t, groups: t.groups.map(g => ({ ...g, items: g.items.map(() => all[i++]) })) }));
  });
  const used = $derived(TERMS.filter(t => applies(t, app.spec)));
</script>

{#if parts.length}
  <aside class="notes" aria-label="重點整理">
    <div class="hd">
      <h2>重點整理</h2>
      <button class="btn sm" type="button" onclick={() => (app.overview = true)}>術語總覽</button>
    </div>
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
    <div class="used">
      <span class="note">這個模型用到的術語</span>
      <div class="chips">{#each used as t}<button type="button" class="chip" onclick={() => openTerm(t.id)}>{t.abbr && t.abbr.length <= 6 ? t.abbr : t.name}</button>{/each}</div>
    </div>
  </aside>
{/if}

<style>
  .notes{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px 14px;display:flex;flex-direction:column;gap:10px;min-width:0}
  @media (min-width:1180px){ .notes{position:sticky;top:12px;max-height:calc(100vh - 24px);overflow:auto;overscroll-behavior:contain} }
  .hd{display:flex;justify-content:space-between;align-items:center;gap:8px}
  h2{font-size:.9rem;margin:0;font-weight:600}
  .topic{display:flex;flex-direction:column;gap:8px}
  .sub{display:flex;flex-direction:column;gap:3px}
  h4{font-size:.74rem;font-weight:600;margin:0;color:var(--muted);letter-spacing:.04em}
  h3{font-size:.84rem;color:var(--accent);font-weight:700;margin:0;padding-bottom:3px;border-bottom:2px solid color-mix(in srgb,var(--accent) 35%,var(--line))}
  .keys{margin:0;padding-left:18px;font-size:.84rem;display:flex;flex-direction:column;gap:6px}
  .used{display:flex;flex-direction:column;gap:5px;border-top:1px solid var(--line);padding-top:8px}
  .chips{display:flex;flex-wrap:wrap;gap:5px}
  .chip{cursor:pointer;font-family:var(--font-body)}
  .chip:hover{border-color:var(--accent);color:var(--accent)}
</style>
