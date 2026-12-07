<!--
  選模型的兩種方式：
   1. 直接輸入 Hugging Face 名稱（例如 Qwen/Qwen2.5-VL-7B-Instruct），按 Enter 載入
   2. 打開選單，從最近看過 / 內建範例 / 有 trace 的模型 / Hugging Face 搜尋結果中選；上方的系列按鈕可以只看某個系列（模型少的系列收在「更多」）
  官方量化版（-AWQ、-GPTQ-Int4、-FP8…）不另外列，收在原始模型底下，在摘要卡的「精度」切換；搜尋時打出量化方式（例如「awq」）才會列出來。
  同一個輸入框兼做搜尋：打字時選單會即時篩選。在頁面任何地方按 / 可以跳到這個輸入框。
-->
<script>
  import { app, loadModel, loadPreset } from "../lib/app.svelte.js";
  import { MODELS, INFO, VARIANTS } from "../lib/presets.js";
  import { MODALITY, modalities, pickerFamily, pickerGroup } from "../lib/modelData.js";
  import { searchModels } from "../lib/hf.js";
  import ModelList from "./ModelList.svelte";
  import { untrack } from "svelte";

  let q = $state(app.id), open = $state(false), active = $state(-1), input = $state();
  let hf = $state.raw([]), hfStatus = $state(""), timer, ctrl;
  /** 系列篩選（"" = 全部） */
  let fam = $state(""), moreFams = $state(false);
  const catalog = MODELS.map(model => ({ id: model.id, family: pickerFamily(model.family), title: pickerGroup(model) }));
  const famList = [...new Map(catalog.map(m => [m.family.id, m.family])).values()];
  const famCount = new Map();
  for (const { family } of catalog) famCount.set(family.id, (famCount.get(family.id) || 0) + 1);
  const MAIN = 7;
  const mainFams = new Set([...famList].sort((a, b) => famCount.get(b.id) - famCount.get(a.id)).slice(0, MAIN).map(f => f.id));
  const shownFams = $derived(famList.filter(f => moreFams || mainFams.has(f.id) || f.id === fam || f.id === "draft"));
  $effect(() => { q = app.id; });

  // 最近看過：成功畫出圖的模型，最新的在前，最多 5 個，記在這個瀏覽器
  const RECENT_KEY = "recent_models", RECENT_MAX = 5;
  let recent = $state((() => { try { const r = JSON.parse(localStorage.getItem(RECENT_KEY)); return Array.isArray(r) ? r.filter(x => typeof x === "string").slice(0, RECENT_MAX) : []; } catch (_) { return []; } })());
  $effect(() => {
    const id = app.id;
    // 本機檔案不記（名稱是檔名，點了也開不回來）
    if (!app.graph || !id || app.configSrc === "local" || untrack(() => recent[0]) === id) return;
    recent = [id, ...untrack(() => recent).filter(x => x !== id)].slice(0, RECENT_MAX);
    try { localStorage.setItem(RECENT_KEY, JSON.stringify(recent)); } catch (_) {}
  });

  const tagsFor = (id, extra = []) => {
    const m = INFO[id], c = m?.config;
    return [
      // 只有文字的模型不標（大多數都是），多模態才列出支援的輸入
      ...(m && modalities(m).some(x => x !== "text") ? modalities(m).map(x => ({ k: "mod " + x, text: MODALITY[x] })) : []),
      ...(c?.quantization_config ? [{ k: "q", text: String(c.quantization_config.quant_method).toUpperCase() }] : []),
      ...(VARIANTS[id] ? [{ k: "qv", text: `${VARIANTS[id].length} 個量化版`, title: VARIANTS[id].map(v => v.slice(id.length + 1)).join("、") }] : []),
      ...(app.traceIds.includes(id) ? [{ k: "tr", text: "Trace" }] : []),
      ...(m?.note ? [{ k: "ex", text: "推測 config" }] : []),
      ...extra];
  };

  // 搜尋：忽略大小寫和空白、- _ /，查詢拆成詞，每個詞都要出現在名稱裡某一段的開頭
  // （段落 = 分隔符號之後、字母和數字交界處；版本號裡的點保留）。
  // 「llama 3」「qwen 2.5 7b」「gemma3」都找得到，但「3」不會配到 13b、「7b」不會配到 57B
  function tok(s) {
    s = s.toLowerCase();
    let out = "", sep = true, prev = "";
    const starts = new Set();
    for (let i = 0; i < s.length; i++) {
      const c = s[i], vdot = c === "." && /\d/.test(s[i - 1] || "") && /\d/.test(s[i + 1] || "");
      if (!vdot && /[\s\-_./:]/.test(c)) { sep = true; continue; }
      if (sep || (prev !== "." && c !== "." && /\d/.test(c) !== /\d/.test(prev))) starts.add(out.length);
      out += c; prev = c; sep = false;
    }
    return { out, starts };
  }
  const tokCache = new Map();
  const tokOf = s => tokCache.get(s) ?? (tokCache.set(s, tok(s)), tokCache.get(s));
  const hasWord = ({ out, starts }, w) => { for (let i = out.indexOf(w); i >= 0; i = out.indexOf(w, i + 1)) if (starts.has(i)) return true; return false; };
  const showAll = $derived(!q.trim() || q.trim().toLowerCase() === app.id.toLowerCase());
  const words = $derived(showAll ? [] : q.split(/[\s/]+/).map(w => tok(w).out).filter(Boolean));
  // 也比對系列名稱（例如打「mixtral」或「liquid」）
  const hits = (...labels) => words.every(w => labels.some(label => hasWord(tokOf(label), w)));

  const groups = $derived.by(() => {
    // 量化版只有在查詢指名量化方式（原始模型的名稱配不到）時才列
    const presets = new Map();
    for (const { id, family, title } of catalog) {
      if (fam && family.id !== fam) continue;
      if (!hits(id, title, family.title)) continue;
      const base = INFO[id].base;
      if (base && (showAll || hits(base, title, family.title))) continue;
      if (!presets.has(title)) presets.set(title, []);
      presets.get(title).push({ id, preset: true, tags: tagsFor(id) });
    }
    const traced = fam ? [] : app.traceIds.filter(id => !INFO[id] && hits(id)).map(id => ({ id, tags: tagsFor(id) }));
    const known = new Set([...MODELS.map(m => m.id), ...app.traceIds]);
    const fromHf = showAll || fam ? [] : hf.filter(m => !known.has(m.id)).map(m => ({ id: m.id, tags: [
      ...(m.pipeline ? [{ k: "", text: m.pipeline }] : []), ...(m.downloads ? [{ k: "", text: "↓ " + fmtN(m.downloads) }] : [])] }));
    const rec = showAll && !fam ? recent.map(id => ({ id, preset: !!INFO[id], tags: tagsFor(id) })) : [];
    return [
      { title: "最近看過", items: rec },
      ...Array.from(presets, ([title, items]) => ({ title, items })),
      { title: "有 Trace 的模型", items: traced },
      { title: "Hugging Face 搜尋", items: fromHf }];
  });
  const flat = $derived(groups.flatMap(g => g.items));
  const fmtN = n => n >= 1e6 ? (n / 1e6).toFixed(1) + "M" : n >= 1e3 ? (n / 1e3).toFixed(0) + "K" : String(n);

  function search(){
    clearTimeout(timer); ctrl?.abort();
    const k = q.trim();
    if (k.length < 2 || k === app.id) { hf = []; hfStatus = ""; return; }
    hfStatus = "正在搜尋 Hugging Face…";
    timer = setTimeout(async () => {
      ctrl = new AbortController();
      try { hf = await searchModels(k, ctrl.signal); hfStatus = hf.length ? "" : "Hugging Face 上沒有找到其他符合的模型。"; }
      catch (e) { if (e.name !== "AbortError") { hf = []; hfStatus = "連不到 Hugging Face 搜尋，只列出內建範例和有 trace 的模型。仍然可以直接輸入完整名稱載入。"; } }
    }, 300);
  }
  function pick(it){
    open = false; active = -1; q = it.id;
    if (it.preset) loadPreset(it.id); else loadModel(it.id);
    input?.blur();
  }
  function submit(e){
    e.preventDefault();
    if (open && active >= 0 && flat[active]) return pick(flat[active]);
    open = false;
    const id = q.trim();
    if (INFO[id]?.family === "draft") loadPreset(id);
    else if (id) loadModel(id);
  }
  function key(e){
    if (e.key === "ArrowDown"){ e.preventDefault(); open = true; active = Math.min(flat.length - 1, active + 1); }
    else if (e.key === "ArrowUp"){ e.preventDefault(); active = Math.max(-1, active - 1); }
    else if (e.key === "Escape"){ open = false; active = -1; }
  }
  let focused = $state(false);
  // 按 / 跳到模型輸入框（正在輸入文字時不攔截）
  function globalKey(e){
    if (e.key !== "/" || e.metaKey || e.ctrlKey || e.altKey) return;
    const t = e.target, tag = t?.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || t?.isContentEditable) return;
    e.preventDefault(); input?.focus(); input?.select(); open = true;
  }
  function toggleMenu(){ open = !open; active = -1; if (open) { input.focus(); input.select(); } }
</script>

<svelte:window onkeydown={globalKey} />
{#if open}<div class="scrim" aria-hidden="true" onmousedown={() => { open = false; active = -1; }}></div>{/if}
<form class="picker" onsubmit={submit} autocomplete="off">
  <div class="combo">
    <input bind:this={input} class="input" type="text" bind:value={q} spellcheck="false"
      placeholder="模型名稱或網址，例如 Qwen/Qwen2.5-7B"
      title="Hugging Face 模型名稱或網址。可以接子資料夾或檔案，例如 unsloth/Qwen3-30B-A3B-GGUF/UD-Q4_K_XL，或貼 …/tree/main/子資料夾 的網址"
      role="combobox" aria-label="模型名稱或搜尋" aria-expanded={open} aria-controls="model-list" aria-autocomplete="list"
      aria-activedescendant={active >= 0 ? `model-list-${active}` : undefined}
      oninput={() => { open = true; active = -1; search(); }} onkeydown={key} onfocus={() => (focused = true)} onblur={() => { focused = false; setTimeout(() => (open = false), 120); }} />
    {#if app.loading}<span class="st" aria-live="polite">載入中…</span>{:else if !focused}<kbd class="kbd st" title="按 / 跳到這裡">/</kbd>{/if}
    <button type="button" class="menu-btn" aria-label="打開模型選單" aria-expanded={open} onmousedown={e => e.preventDefault()} onclick={toggleMenu}>
      <svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 6l4 4 4-4" /></svg>
    </button>
    {#if open}
      <div class="pop">
        <div class="fams">
        <div class="fl" role="group" aria-label="依模型系列篩選">
          <button type="button" class="fam" aria-pressed={fam === ""} onmousedown={e => e.preventDefault()} onclick={() => { fam = ""; active = -1; }}>全部</button>
          {#each shownFams as f (f.id)}
            <button type="button" class="fam" aria-pressed={fam === f.id} onmousedown={e => e.preventDefault()} onclick={() => { fam = fam === f.id ? "" : f.id; active = -1; }}>{f.title}</button>
          {/each}
        </div>
        {#if famList.length > MAIN}
          <!-- 固定在右上角：展開、收起都在同一個位置，不會跟著按鈕數量跳 -->
          <button type="button" class="more" aria-expanded={moreFams} onmousedown={e => e.preventDefault()} onclick={() => (moreFams = !moreFams)}>
            {moreFams ? "收起" : `更多 ${famList.length - mainFams.size}`}<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 6l4 4 4-4" /></svg></button>
        {/if}
        </div>
        <ModelList {groups} {active} current={INFO[app.id]?.base ?? app.id} reveal={showAll} onpick={pick} status={hfStatus} listId="model-list" /></div>
    {/if}
  </div>
</form>

<style>
  .picker{display:flex;align-items:center;min-width:0}
  .combo{position:relative;flex:1 1 auto;display:flex;min-width:0;z-index:31}
  /* 選單打開時把後面的頁面調暗，讓選單的邊界清楚 */
  .scrim{position:fixed;inset:0;z-index:30;background:var(--scrim);animation:fade .12s ease-out}
  @keyframes fade{from{opacity:0}}
  .combo .input{flex:1;min-width:0;font-family:var(--font-mono);font-size:var(--fs-ui);padding-right:72px}
  .st{position:absolute;right:44px;top:50%;transform:translateY(-50%);pointer-events:none;font-size:var(--fs-label);color:var(--muted)}
  kbd.st{font-size:var(--fs-meta)}
  /* 觸控裝置沒有實體鍵盤的 / 快捷鍵 */
  @media (hover:none) and (pointer:coarse){ kbd.st{display:none} .combo .input{padding-right:44px} }
  .menu-btn{position:absolute;right:1px;top:1px;bottom:1px;width:34px;border:0;border-left:1px solid var(--line);background:var(--panel);border-radius:0 var(--r) var(--r) 0;display:grid;place-items:center;color:var(--muted)}
  .menu-btn:hover{color:var(--fg)}
  .menu-btn svg{width:14px;height:14px;fill:none;stroke:currentColor;stroke-width:1.6}
  .menu-btn[aria-expanded="true"] svg{transform:rotate(180deg)}
  .fams{display:flex;align-items:flex-start;gap:8px;padding:8px 10px;border-bottom:1px solid var(--line)}
  .fl{display:flex;flex-wrap:wrap;gap:4px;flex:1;min-width:0}
  .more{all:unset;cursor:pointer;flex:none;display:inline-flex;align-items:center;gap:2px;height:24px;padding:0 4px;font-size:var(--fs-label);color:var(--muted);white-space:nowrap;border-radius:var(--r-sm)}
  .more:hover{color:var(--fg)}
  .more:focus-visible{outline:2px solid var(--accent);outline-offset:1px}
  .more svg{width:12px;height:12px;fill:none;stroke:currentColor;stroke-width:1.6}
  .more[aria-expanded=true] svg{transform:rotate(180deg)}
  @media (pointer:coarse){ .more{height:32px;padding:0 8px} }
  .fam{border:1px solid var(--line);background:var(--panel);color:var(--muted);border-radius:var(--r-sm);padding:2px 8px;font-size:var(--fs-label);line-height:18px;cursor:pointer}
  .fam:hover{color:var(--fg)}
  .fam[aria-pressed=true]{border-color:var(--fg);color:var(--fg);background:var(--bg)}
  .pop{--panel:var(--raised);position:absolute;left:0;right:0;top:calc(100% + 6px);z-index:30;background:var(--panel);border:1px solid color-mix(in srgb,var(--fg) 22%,var(--line));border-radius:var(--r-lg);
    box-shadow:0 1px 2px #0000001a,0 12px 32px #00000026;overflow:hidden}
</style>
