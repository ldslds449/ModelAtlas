<!-- 分頁列：tabs = [{key, label, sub?, title?, disabled?}]；sub 是標籤下的一行小字（說明資料從哪來）；右側可以放工具列 -->
<script>
  let { tabs, current = $bindable(), tools } = $props();
  function key(e, i){
    const d = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0; if (!d) return;
    let j = i;
    do j = (j + d + tabs.length) % tabs.length; while (tabs[j].disabled && j !== i);
    const n = tabs[j]; current = n.key;
    e.currentTarget.parentElement.querySelector(`[data-k="${n.key}"]`)?.focus();
  }
</script>

<div class="tabs" role="tablist">
  {#each tabs as t, i}
    <button class="tab" role="tab" type="button" data-k={t.key} id="tab-{t.key}" aria-controls="pane-{t.key}" aria-selected={current === t.key}
      aria-disabled={t.disabled || undefined} title={t.title}
      tabindex={current === t.key ? 0 : -1} onclick={() => { if (!t.disabled) current = t.key; }} onkeydown={e => key(e, i)}>
      <span class="l">{t.label}</span>{#if t.sub}<span class="s">{t.sub}</span>{/if}
    </button>
  {/each}
  {#if tools}<div class="toolbar">{@render tools()}</div>{/if}
</div>

<style>
  .tabs{display:flex;gap:4px;border-bottom:1px solid var(--line);flex-wrap:wrap;align-items:flex-end}
  .tab{background:none;border:0;border-bottom:2px solid transparent;padding:6px 12px;color:var(--muted);font-weight:500;display:flex;flex-direction:column;align-items:flex-start;gap:1px;text-align:left}
  .tab .s{font-size:.7rem;font-weight:400;color:var(--muted)}
  .tab[aria-selected=true]{color:var(--fg);border-bottom-color:var(--accent)}
  .tab[aria-disabled=true]{opacity:.5;cursor:not-allowed}
  .toolbar{margin-left:auto;display:flex;gap:6px;flex-wrap:wrap;padding-bottom:6px;align-items:center}
  .toolbar :global(.btn){padding:4px 10px;font-size:.82rem}
  .toolbar :global(.btn[aria-pressed=true]){border-color:var(--accent);color:var(--accent)}
</style>
