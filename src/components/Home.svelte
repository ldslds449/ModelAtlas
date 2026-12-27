<!-- 入口頁（沒有 model / page 參數時）：四個主題：模型計算圖、術語百科、論文庫、最新趨勢 -->
<script>
  import { app, loadPreset, openGlossary, openPapers, openTrends } from "../lib/app.svelte.js";
  import { PRESETS } from "../lib/presets.js";
  import { TERMS } from "../lib/glossary.js";
  import { CORE_TERMS, LIBRARY, TOPICS } from "../lib/papers.js";
  import { TRENDS, AREAS, UPDATED } from "../lib/trends.js";
  import { COMPARISONS } from "../lib/comparisons.js";
  import { SECTIONS, CAT_COLOR } from "../lib/glossaryNav.js";
  import ModelPicker from "./ModelPicker.svelte";

  // 挑幾個架構差異大的模型當起點，每個附一句「可以看什麼」
  const FEATURED = [
    ["Qwen/Qwen3-8B", "標準的 dense decoder：GQA、RoPE、SwiGLU"],
    ["deepseek-ai/DeepSeek-V3", "MLA 壓縮 KV cache，256 個 expert 的 MoE"],
    ["openai/gpt-oss-20b", "sliding window 和全域層交錯、attention sink、MXFP4"],
    ["Qwen/Qwen3-Next-80B-A3B-Instruct", "Gated DeltaNet 和 attention 混合"],
    ["moonshotai/Kimi-K2-Instruct", "一兆參數的 MoE，結構接近 DeepSeek V3"],
    ["Qwen/Qwen3-VL-8B-Instruct", "影像 encoder + 語言模型"],
    ["mistralai/Mistral-7B-Instruct-v0.3", "早期的 GQA + sliding window"],
    ["openai-community/gpt2", "最早期的 GPT：LayerNorm、絕對位置、MHA"],
  ].filter(([id]) => PRESETS[id]);

  // 入口直接列出比較常被查的術語
  const POPULAR = ["kvcache", "gqa", "mla", "moe", "rope", "sliding", "linear-attn", "prefill-decode", "flash-attention", "speculative", "kquant", "lora"]
    .map(id => TERMS.find(t => t.id === id)).filter(Boolean);
  let q = $state("");
  let pq = $state("");
  const searchPapers = e => { e.preventDefault(); openPapers({}, pq.trim() ? { view: "list", q: pq.trim(), sort: "rel" } : {}); };
  function search(e) { e.preventDefault(); app.gq = q.trim(); openGlossary({}); }
</script>

<div class="home">
  <header class="hero">
    <h1>看懂一個 LLM 由什麼組成</h1>
    <p>選一個模型，看它的計算圖、權重和記憶體；也可以從術語開始，用白話和圖解了解每個設計，或直接查論文和最近的趨勢。</p>
  </header>

  <div class="two">
    <section class="pane" aria-labelledby="h-graph">
      <div class="ph">
        <svg class="ic" viewBox="0 0 24 24" aria-hidden="true"><rect x="8" y="2.5" width="8" height="5" rx="1" /><rect x="3" y="16.5" width="8" height="5" rx="1" /><rect x="13" y="16.5" width="8" height="5" rx="1" /><path d="M12 7.5v4.5M7 16.5V12h10v4.5" /></svg>
        <h2 id="h-graph">模型計算圖</h2>
      </div>
      <p class="lead">輸入 Hugging Face 上的模型名稱或網址，依 config.json 畫出每一層的運算、權重形狀和執行需要的記憶體。</p>
      <ModelPicker />
      <div class="lbl">從這些模型開始</div>
      <ul class="models">
        {#each FEATURED as [id, note]}
          <li><button type="button" onclick={() => loadPreset(id)}><span class="mid">{id.split("/")[1]}</span><span class="org">{id.split("/")[0]}</span><span class="note">{note}</span></button></li>
        {/each}
      </ul>
    </section>

    <section class="pane" aria-labelledby="h-glossary">
      <div class="ph">
        <svg class="ic" viewBox="0 0 24 24" aria-hidden="true"><path d="M4 4.5h6a2 2 0 0 1 2 2v13a1.5 1.5 0 0 0-1.5-1.5H4zM20 4.5h-6a2 2 0 0 0-2 2v13a1.5 1.5 0 0 1 1.5-1.5H20z" /></svg>
        <h2 id="h-glossary">術語百科</h2>
      </div>
      <p class="lead">{CORE_TERMS.length} 個術語、{COMPARISONS.length} 張比較表，從 attention 的各種變形到量化、推論服務、訓練和微調。每個術語都有圖解和優缺點。</p>
      <form class="gs" onsubmit={search} role="search">
        <input class="input" type="search" bind:value={q} placeholder="搜尋術語，例如 GQA、量化、prefill" aria-label="搜尋術語" />
        <button class="btn" type="submit">搜尋</button>
      </form>
      <div class="lbl">常查的術語</div>
      <div class="chips">
        {#each POPULAR as t}<button type="button" class="chip" style:--cc="var(--{CAT_COLOR[t.cat]})" title={t.summary} onclick={() => openGlossary({ term: t.id })}>{t.abbr && t.abbr.length <= 8 ? t.abbr : t.name}</button>{/each}
      </div>
      <div class="lbl">依主題瀏覽</div>
      <div class="secs">
        {#each SECTIONS as s}
          <div class="sec">
            <b>{s.title}</b>
            <div class="cats">{#each s.cats as c}<button type="button" class="cat" style:--cc="var(--{CAT_COLOR[c]})" onclick={() => { const t = CORE_TERMS.find(x => x.cat === c); if (t) openGlossary({ term: t.id }); }}><i></i>{c}</button>{/each}</div>
          </div>
        {/each}
      </div>
      <div class="lbl">比較表</div>
      <div class="cmps">
        {#each COMPARISONS as c}<button type="button" class="cmp" onclick={() => openGlossary({ cmp: c.id })}>{c.title.split("：")[0]}</button>{/each}
      </div>
    </section>

    <section class="pane" aria-labelledby="h-papers">
      <div class="ph">
        <svg class="ic" viewBox="0 0 24 24" aria-hidden="true"><path d="M6 2.5h8.5L19 7v14.5H6zM14.5 2.5V7H19M9 11.5h7M9 14.5h7M9 17.5h4" /></svg>
        <h2 id="h-papers">論文庫</h2>
      </div>
      <p class="lead">{LIBRARY.length} 篇論文，依主題和分支整理成心智圖，點論文直接到 arXiv；也可以搜尋、篩選和匯出。</p>
      <form class="gs" onsubmit={searchPapers} role="search">
        <input class="input" type="search" bind:value={pq} placeholder="搜尋論文，例如 MLA、speculative" aria-label="搜尋論文" />
        <button class="btn" type="submit">搜尋</button>
      </form>
      <div class="lbl">依主題瀏覽</div>
      <ul class="lines tps">
        {#each TOPICS as t}<li><button type="button" onclick={() => openPapers({}, { topic: t.id })}><b>{t.title}</b><span>{t.branches.map(b => b.title).slice(0, 4).join("、")}{t.branches.length > 4 ? "…" : ""}</span></button></li>{/each}
      </ul>
      <button type="button" class="btn sm all" onclick={() => openPapers({}, {})}>打開心智圖</button>
    </section>

    <section class="pane" aria-labelledby="h-trends">
      <div class="ph">
        <svg class="ic" viewBox="0 0 24 24" aria-hidden="true"><path d="M3.5 20.5h17M4.5 16l5-5.5 4 3.5 6-8M15.5 6h4v4" /></svg>
        <h2 id="h-trends">最新趨勢</h2>
      </div>
      <p class="lead">模型、結構、推論、訓練、agent 和安全，各自正在往哪裡走。每一則都附來源，也寫明還不確定的地方。整理於 {UPDATED}。</p>
      <ul class="lines">
        {#each Object.keys(AREAS).map(a => TRENDS.find(t => t.area === a)) as t}<li><button type="button" onclick={() => openTrends({ trend: t.id })}><b>{t.title}</b><span>{AREAS[t.area][0]}</span></button></li>{/each}
      </ul>
      <button type="button" class="btn sm all" onclick={() => openTrends({})}>看全部 {TRENDS.length} 則</button>
    </section>
  </div>
</div>

<style>
  .home{display:flex;flex-direction:column;gap:20px;padding-block:8px 32px}
  .hero h1{white-space:normal;margin:0;font-size:clamp(1.4rem,1.1rem + 1.2vw,2rem);font-weight:600;letter-spacing:-.01em}
  .hero p{margin:8px 0 0;color:var(--muted);max-width:52em;line-height:1.7}
  .two{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;align-items:start}
  @media (max-width:900px){ .two{grid-template-columns:minmax(0,1fr)} }
  .pane{border:1px solid var(--line);background:var(--panel);border-radius:var(--r-lg);padding:18px 20px;display:flex;flex-direction:column;gap:12px;min-width:0}
  .ph{display:flex;align-items:center;gap:10px}
  .ph h2{margin:0;font-size:1.25rem;font-weight:600}
  .ic{width:24px;height:24px;fill:none;stroke:currentColor;stroke-width:1.5;stroke-linejoin:round;stroke-linecap:round;flex:none}
  .lead{margin:0;color:var(--muted);line-height:1.7}
  .lbl{font-size:var(--fs-label);color:var(--muted);margin-top:4px}
  .models{list-style:none;margin:0;padding:0;display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:6px}
  .models button{all:unset;box-sizing:border-box;cursor:pointer;width:100%;height:100%;border:1px solid var(--line);border-radius:var(--r);padding:8px 10px;display:grid;grid-template-columns:1fr auto;column-gap:8px;row-gap:2px;background:var(--bg)}
  .models button:hover{border-color:var(--edge)}
  .mid{font-family:var(--font-mono);font-size:var(--fs-label);font-weight:500;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  .org{font-size:var(--fs-meta);color:var(--muted);align-self:center}
  .note{grid-column:1/-1;font-size:var(--fs-label);color:var(--muted);line-height:1.5}
  .lines{list-style:none;margin:0;padding:0;display:flex;flex-direction:column}
  .tps{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,240px),1fr));column-gap:20px}
  .tps li{border-top:1px solid var(--line)}
  .lines li + li{border-top:1px solid var(--line)}
  .lines button{all:unset;box-sizing:border-box;cursor:pointer;width:100%;padding:8px 2px;display:flex;flex-direction:column;gap:2px}
  .lines button:hover b{text-decoration:underline;text-underline-offset:3px}
  .lines button:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
  .lines b{font-size:var(--fs-ui);font-weight:500}
  .lines span{font-size:var(--fs-label);color:var(--muted);line-height:1.5}
  .all{align-self:flex-start}
  .gs{display:flex;gap:8px}
  .gs .input{flex:1;min-width:0}
  .chips{display:flex;flex-wrap:wrap;gap:6px}
  .chip{all:unset;cursor:pointer;font-size:var(--fs-label);padding:3px 10px;border:1px solid var(--line);border-left:3px solid var(--cc);border-radius:var(--r-sm);background:var(--bg)}
  .chip:hover{border-color:var(--cc)}
  .secs{display:flex;flex-direction:column;gap:10px}
  .sec{display:grid;grid-template-columns:6.5em 1fr;gap:8px;align-items:baseline}
  .sec b{font-size:var(--fs-ui);font-weight:600}
  @media (max-width:480px){ .sec{grid-template-columns:1fr} }
  .cats{display:flex;flex-wrap:wrap;gap:4px 12px}
  .cat{all:unset;cursor:pointer;font-size:var(--fs-label);display:inline-flex;align-items:center;gap:5px}
  .cat i{width:8px;height:8px;border-radius:2px;background:var(--cc)}
  .cat:hover{text-decoration:underline;text-underline-offset:3px}
  .cmps{display:flex;flex-wrap:wrap;gap:6px}
  .cmp{all:unset;cursor:pointer;font-size:var(--fs-label);padding:3px 10px;border:1px dashed var(--edge);border-radius:var(--r-sm)}
  .cmp:hover{border-style:solid}
  .models button:focus-visible,.chip:focus-visible,.cat:focus-visible,.cmp:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
</style>
