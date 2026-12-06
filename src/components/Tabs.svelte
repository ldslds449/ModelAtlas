<!-- 分頁列：tabs = [{key, label, sub?, title?, disabled?, note?}]；sub 是標籤下的一行小字（說明資料從哪來），note 是停用時接在標籤後面的原因；右側可以放工具列 -->
<script>
  let { tabs, current = $bindable(), tools } = $props();
  let bar;
  // 換分頁時，分頁列如果在畫面下半部（上面的摘要卡展開了），捲到最上面，讓新分頁的內容有整個畫面可以用
  function reveal() {
    if (!bar || bar.getBoundingClientRect().top < innerHeight * 0.4) return;
    const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    bar.scrollIntoView({ block: "start", behavior: still ? "auto" : "smooth" });
  }
  function go(k) { if (k === current) return; current = k; reveal(); }
  function key(e, i){
    const d = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0; if (!d) return;
    let j = i;
    do j = (j + d + tabs.length) % tabs.length; while (tabs[j].disabled && j !== i);
    const n = tabs[j]; go(n.key);
    e.currentTarget.parentElement.querySelector(`[data-k="${n.key}"]`)?.focus();
  }
</script>

<div class="tabs" role="tablist" bind:this={bar}>
  {#each tabs as t, i}
    <button class="tab" role="tab" type="button" data-k={t.key} id="tab-{t.key}" aria-controls="pane-{t.key}" aria-selected={current === t.key}
      aria-disabled={t.disabled || undefined} title={t.title}
      tabindex={current === t.key ? 0 : -1} onclick={() => { if (!t.disabled) go(t.key); }} onkeydown={e => key(e, i)}>
      <span class="l">{t.label}{#if t.disabled && t.note}<span class="n">{t.note}</span>{/if}</span>{#if t.sub}<span class="s">{t.sub}</span>{/if}
    </button>
  {/each}
  {#if tools}<div class="toolbar">{@render tools()}</div>{/if}
</div>

<style>
  .tabs{scroll-margin-top:8px;display:flex;gap:4px 20px;border-bottom:1px solid var(--line);flex-wrap:wrap;align-items:flex-end}
  .tab{background:none;border:0;border-bottom:2px solid transparent;margin-bottom:-1px;padding:8px 0;color:var(--muted);font-size:var(--fs-body);transition:color .12s,border-color .12s;display:flex;flex-direction:column;align-items:flex-start;gap:1px;text-align:left}
  .tab .s{font-size:var(--fs-meta);font-weight:400;color:var(--muted)}
  .tab:hover:not([aria-disabled=true]){color:var(--fg)}
  .tab[aria-selected=true]{color:var(--fg);border-bottom-color:var(--fg)}
  /* 停用：標籤淡一點，後面用一般次要字色寫出原因（不整個調透明，原因要讀得清楚） */
  .tab[aria-disabled=true]{cursor:not-allowed}
  .tab[aria-disabled=true] .l{color:color-mix(in srgb,var(--muted) 70%,transparent)}
  .n{font-size:var(--fs-label);color:var(--muted);margin-left:6px}
  .toolbar{margin-left:auto;display:flex;gap:8px;flex-wrap:wrap;padding-bottom:8px;align-items:center}
</style>
