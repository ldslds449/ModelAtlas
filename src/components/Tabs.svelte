<!-- 分頁列：tabs = [{key, label}]；右側可以放工具列 -->
<script>
  let { tabs, current = $bindable(), tools } = $props();
  function key(e, i){
    const d = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0; if (!d) return;
    const n = tabs[(i + d + tabs.length) % tabs.length]; current = n.key;
    e.currentTarget.parentElement.querySelector(`[data-k="${n.key}"]`)?.focus();
  }
</script>

<div class="tabs" role="tablist">
  {#each tabs as t, i}
    <button class="tab" role="tab" type="button" data-k={t.key} id="tab-{t.key}" aria-controls="pane-{t.key}" aria-selected={current === t.key}
      tabindex={current === t.key ? 0 : -1} onclick={() => (current = t.key)} onkeydown={e => key(e, i)}>{t.label}</button>
  {/each}
  {#if tools}<div class="toolbar">{@render tools()}</div>{/if}
</div>

<style>
  .tabs{display:flex;gap:4px;border-bottom:1px solid var(--line);flex-wrap:wrap;align-items:flex-end}
  .tab{background:none;border:0;border-bottom:2px solid transparent;padding:8px 12px;color:var(--muted);font-weight:500}
  .tab[aria-selected=true]{color:var(--fg);border-bottom-color:var(--accent)}
  .toolbar{margin-left:auto;display:flex;gap:6px;flex-wrap:wrap;padding-bottom:6px}
  .toolbar :global(.btn){padding:4px 10px;font-size:.82rem}
  .toolbar :global(.btn[aria-pressed=true]){border-color:var(--accent);color:var(--accent)}
</style>
