<!--
  選模型的兩種方式：
   1. 直接輸入 Hugging Face 名稱（例如 Qwen/Qwen2.5-VL-7B-Instruct），按 Enter 或「載入」
   2. 打開選單，從內建範例 / 有 trace 的模型 / Hugging Face 搜尋結果中選；上方的系列按鈕可以只看某個系列
  同一個輸入框兼做搜尋：打字時選單會即時篩選。
-->
<script>
  import { app, loadModel, loadPreset } from "../lib/app.svelte.js";
  import { MODELS, INFO } from "../lib/presets.js";
  import { FAMILIES, MODALITY, modalities } from "../lib/modelData.js";
  import { searchModels } from "../lib/hf.js";
  import ModelList from "./ModelList.svelte";

  let q = $state(app.id), open = $state(false), active = $state(-1), input = $state();
  let hf = $state.raw([]), hfStatus = $state(""), timer, ctrl;
  /** 系列篩選（"" = 全部） */
  let fam = $state("");
  const famList = FAMILIES.filter(f => MODELS.some(m => m.family === f.id));
  const famTitle = Object.fromEntries(FAMILIES.map(f => [f.id, f.title.toLowerCase()]));
  $effect(() => { q = app.id; });

  const tagsFor = (id, extra = []) => {
    const m = INFO[id], c = m?.config;
    return [
      ...(m ? modalities(m).map(x => ({ k: "mod " + x, text: MODALITY[x] })) : []),
      ...(c?.quantization_config ? [{ k: "q", text: String(c.quantization_config.quant_method).toUpperCase() }] : []),
      ...(app.traceIds.includes(id) ? [{ k: "tr", text: "Trace" }] : []),
      ...(m?.note ? [{ k: "ex", text: "推測 config" }] : []),
      ...extra];
  };

  const groups = $derived.by(() => {
    const k = q.trim().toLowerCase();
    const showAll = !k || k === app.id.toLowerCase();
    const match = id => showAll || id.toLowerCase().includes(k);
    // 搜尋也比對系列名稱（例如打「mixtral」或「llava」）
    const pi = MODELS.filter(m => (!fam || m.family === fam) && (match(m.id) || (!showAll && famTitle[m.family].includes(k)))).map(m => ({ id: m.id, preset: true, family: m.family, tags: tagsFor(m.id) }));
    const traced = fam ? [] : app.traceIds.filter(id => !INFO[id] && match(id)).map(id => ({ id, tags: tagsFor(id) }));
    const known = new Set([...MODELS.map(m => m.id), ...app.traceIds]);
    const fromHf = showAll || fam ? [] : hf.filter(m => !known.has(m.id)).map(m => ({ id: m.id, tags: [
      ...(m.pipeline ? [{ k: "", text: m.pipeline }] : []), ...(m.downloads ? [{ k: "", text: "↓ " + fmtN(m.downloads) }] : [])] }));
    return [
      ...FAMILIES.map(g => ({ title: g.title, items: pi.filter(i => i.family === g.id) })),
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
    open = false; if (q.trim()) loadModel(q);
  }
  function key(e){
    if (e.key === "ArrowDown"){ e.preventDefault(); open = true; active = Math.min(flat.length - 1, active + 1); }
    else if (e.key === "ArrowUp"){ e.preventDefault(); active = Math.max(-1, active - 1); }
    else if (e.key === "Escape"){ open = false; active = -1; }
  }
  function toggleMenu(){ open = !open; active = -1; if (open) { input.focus(); input.select(); } }
</script>

{#if open}<div class="scrim" aria-hidden="true" onmousedown={() => { open = false; active = -1; }}></div>{/if}
<form class="picker" onsubmit={submit} autocomplete="off">
  <div class="combo">
    <input bind:this={input} class="input" type="text" bind:value={q} spellcheck="false"
      placeholder="選一個內建模型，或輸入任何 Hugging Face 模型名稱（例如 Qwen/Qwen2.5-VL-7B-Instruct）"
      role="combobox" aria-label="模型名稱或搜尋" aria-expanded={open} aria-controls="model-list" aria-autocomplete="list"
      aria-activedescendant={active >= 0 ? `model-list-${active}` : undefined}
      oninput={() => { open = true; active = -1; search(); }} onkeydown={key} onblur={() => setTimeout(() => (open = false), 120)} />
    <button type="button" class="menu-btn" aria-label="打開模型選單" aria-expanded={open} onmousedown={e => e.preventDefault()} onclick={toggleMenu}>
      <svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 6l4 4 4-4" /></svg>
    </button>
    {#if open}
      <div class="pop">
        <div class="fams" role="group" aria-label="依模型系列篩選">
          <button type="button" class="fam" aria-pressed={fam === ""} onmousedown={e => e.preventDefault()} onclick={() => { fam = ""; active = -1; }}>全部</button>
          {#each famList as f}
            <button type="button" class="fam" aria-pressed={fam === f.id} onmousedown={e => e.preventDefault()} onclick={() => { fam = fam === f.id ? "" : f.id; active = -1; }}>{f.title}</button>
          {/each}
        </div>
        <ModelList {groups} {active} onpick={pick} status={hfStatus} listId="model-list" /></div>
    {/if}
  </div>
  <button class="btn primary" type="submit" disabled={app.loading}>{app.loading ? "載入中…" : "載入"}</button>
</form>

<style>
  .picker{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
  .combo{position:relative;flex:1 1 200px;display:flex;min-width:0;z-index:31}
  /* 選單打開時把後面的頁面調暗，讓選單的邊界清楚 */
  .scrim{position:fixed;inset:0;z-index:30;background:var(--scrim);animation:fade .12s ease-out}
  @keyframes fade{from{opacity:0}}
  .combo .input{flex:1;min-width:0;font-family:var(--font-mono);font-size:.9rem;padding-right:38px}
  .menu-btn{position:absolute;right:1px;top:1px;bottom:1px;width:34px;border:0;border-left:1px solid var(--line);background:var(--panel);border-radius:0 6px 6px 0;display:grid;place-items:center;color:var(--muted)}
  .menu-btn:hover{color:var(--fg)}
  .menu-btn svg{width:14px;height:14px;fill:none;stroke:currentColor;stroke-width:1.6}
  .menu-btn[aria-expanded="true"] svg{transform:rotate(180deg)}
  .fams{display:flex;flex-wrap:wrap;gap:4px;padding:8px 10px;border-bottom:1px solid var(--line)}
  .fam{border:1px solid var(--line);background:var(--panel);color:var(--muted);border-radius:999px;padding:1px 10px;font-size:.76rem;cursor:pointer}
  .fam:hover{color:var(--fg)}
  .fam[aria-pressed=true]{border-color:var(--accent);color:var(--accent);background:color-mix(in srgb,var(--accent) 10%,var(--panel))}
  .pop{--panel:var(--raised);position:absolute;left:0;right:0;top:calc(100% + 6px);z-index:30;background:var(--panel);border:1px solid color-mix(in srgb,var(--fg) 22%,var(--line));border-radius:10px;
    box-shadow:0 2px 6px #0000001f,0 16px 40px #00000038;overflow:hidden}
</style>
