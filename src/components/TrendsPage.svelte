<!-- 最新趨勢（?page=trends，&trend=<id> 捲到那一則）。內容在 lib/trends.js；「內建模型」的數字由 config 現算 -->
<script>
  import { app, openTrends, openTerm, loadPreset } from "../lib/app.svelte.js";
  import { TRENDS, STAGES, AREAS, UPDATED } from "../lib/trends.js";
  import { PAPER_BY_ID, TERM_BY_ID, paperUrl } from "../lib/papers.js";
  import { PRESETS } from "../lib/presets.js";
  import { shortName } from "../lib/glossaryNav.js";
  import { usage } from "../lib/libraryStats.js";
  import { tick } from "svelte";

  const stats = new Map(TRENDS.filter(t => t.count.length).map(t => [t.id, usage(t.count)]));
  const total = [...stats.values()][0].total;
  $effect(() => { const id = app.gSel.trend; if (id) tick().then(() => document.getElementById("tr-" + id)?.scrollIntoView({ block: "start" })); });
</script>

<main class="tp">
  <header>
    <h1>最新趨勢</h1>
    <p>LLM 的結構、推論、訓練和 agent 正在往哪裡走，共 {TRENDS.length} 則。整理於 {UPDATED}，每一則都附來源；「已經普及」這類階段是整理時的判斷。</p>
  </header>

  <nav aria-label="趨勢目錄">
    {#each Object.entries(AREAS) as [a, name]}<section><h2>{name}</h2><ul>
      {#each TRENDS.filter(t => t.area === a) as t}<li><button type="button" onclick={() => openTrends({ trend: t.id })}>{t.title}</button><span class="st {t.stage}">{STAGES[t.stage]}</span></li>{/each}
    </ul></section>{/each}
  </nav>

  {#each TRENDS as t (t.id)}
    {@const s = stats.get(t.id)}
    <article id="tr-{t.id}">
      <div class="txt">
        <h2>{t.title}</h2>
        <p class="one">{t.one}</p>
        <h3>為什麼發生</h3><p>{t.why}</p>
        <h3>目前看到的</h3><p>{t.now}</p>
        <h3>還不確定的</h3><p>{t.open}</p>
        <p class="src">來源：{#each t.sources as [l, u], i}{i ? "、" : ""}<a href={u} target="_blank" rel="noopener noreferrer">{l}</a>{/each}</p>
      </div>
      <aside>
        <div class="st {t.stage}">{STAGES[t.stage]}</div>
        {#if t.chart}
          <div class="chart"><h3>{t.chart.title}</h3>
            {#each t.chart.rows as [l, v, n]}<div class="bar"><span>{l}</span><i><b style:width="{t.chart.unit ? v / Math.max(...t.chart.rows.map(r => r[1])) * 100 : v}%"></b></i><span class="n">{v}{t.chart.unit ? " " + t.chart.unit : "%"}{n ? `（${n}）` : ""}</span></div>{/each}
          </div>
        {/if}
        {#if s}
          <div class="chart"><h3>{s.total} 個內建模型裡，用到的有</h3>
            {#each s.rows as r}<div class="bar"><span>{shortName(r.term)}</span><i><b style:width="{r.n / s.total * 100}%"></b></i><span class="n">{r.n} 個</span></div>{/each}
          </div>
        {/if}
        <div class="lnk"><h3>相關術語</h3><p>{#each t.terms.map(i => TERM_BY_ID.get(i)) as x}<button type="button" onclick={() => openTerm(x.id)}>{shortName(x)}</button>{/each}</p></div>
        {#if t.papers.length}<div class="lnk"><h3>論文</h3><p>{#each t.papers.map(i => PAPER_BY_ID.get(i)) as x}<a href={paperUrl(x.id)} target="_blank" rel="noopener noreferrer">{x.name}</a>{/each}</p></div>{/if}
        {#if t.models.length}<div class="lnk"><h3>看計算圖</h3><p>{#each t.models.filter(m => PRESETS[m]) as m}<button type="button" onclick={() => loadPreset(m)}>{m.split("/")[1]}</button>{/each}</p></div>{/if}
      </aside>
    </article>
  {/each}
  <p class="foot">「內建模型」的數字來自這個網站收錄的 {total} 個模型，包含同一模型的不同大小和量化版本，不代表整個市場的比例。</p>
</main>

<style>
  .tp{display:flex;flex-direction:column;gap:32px;max-width:1100px;min-width:0;padding-bottom:40px}
  h1{white-space:normal;margin:0 0 6px;font-size:1.5rem;font-weight:600}
  header p{margin:0;color:var(--muted);line-height:1.7;max-width:46em}
  nav{columns:2;column-gap:40px}
  nav section{break-inside:avoid;padding-bottom:18px}
  nav h2{font-size:var(--fs-ui)}
  nav ul{margin:4px 0 0;padding:0;list-style:none}
  nav li{padding:4px 0;line-height:1.5}
  button{all:unset;cursor:pointer;text-decoration:underline;text-decoration-color:var(--edge);text-underline-offset:3px}
  button:hover{text-decoration-color:currentColor}
  button:focus-visible{outline:2px solid var(--accent);outline-offset:2px;border-radius:var(--r-sm)}
  .st{font-size:var(--fs-label);color:var(--muted);white-space:nowrap}
  .st.spread{color:var(--ok)} .st.rising{color:var(--emb)} .st.early{color:var(--warn)}
  nav .st{margin-left:8px}
  aside .st{font-weight:600}
  article{display:grid;grid-template-columns:minmax(0,1fr) 320px;gap:20px 40px;border-top:1px solid var(--line);padding-top:24px;scroll-margin-top:8px}
  h2{margin:0;font-size:1.25rem;font-weight:600;line-height:1.4}
  h3{margin:0;font-size:var(--fs-label);font-weight:500;color:var(--muted)}
  .txt h3{margin-top:14px}
  .txt p{margin:2px 0 0;line-height:1.8;max-width:42em}
  .txt .one{margin-top:6px;font-size:var(--fs-body);line-height:1.6}
  .txt .src{margin-top:14px;font-size:var(--fs-label);color:var(--muted);line-height:1.7}
  .src a{color:inherit;text-underline-offset:3px}
  aside{display:flex;flex-direction:column;gap:16px;font-size:var(--fs-label);min-width:0}
  .chart{display:flex;flex-direction:column;gap:6px}
  .bar{display:grid;grid-template-columns:92px minmax(0,1fr) 7em;gap:8px;align-items:center}
  .bar > span:first-child{overflow-wrap:anywhere;line-height:1.35}
  .bar i{height:8px;background:var(--sh-bg);border-radius:var(--r-xs);overflow:hidden}
  .bar b{display:block;height:100%;background:var(--attn);min-width:1px}
  .bar .n{font-variant-numeric:tabular-nums;color:var(--muted)}
  .lnk p{margin:4px 0 0;display:flex;flex-wrap:wrap;gap:6px 14px;line-height:1.5}
  .lnk button{overflow-wrap:anywhere}
  .lnk a{color:inherit;text-decoration-color:var(--edge);text-underline-offset:3px}
  .foot{margin:0;color:var(--muted);font-size:var(--fs-label);line-height:1.7;border-top:1px solid var(--line);padding-top:14px}
  @media (max-width:820px){ article{grid-template-columns:minmax(0,1fr)} nav{columns:1} }
  @media (pointer:coarse){ .lnk p{gap:12px 16px} nav li{padding:8px 0} }
</style>
