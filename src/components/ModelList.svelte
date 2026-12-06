<!-- 模型選單的清單（分組、鍵盤選取的高亮由上層控制） -->
<script>
  let { groups, active = -1, current = "", reveal = false, onpick, status = "", listId } = $props();
  let flat = $derived(groups.flatMap(g => g.items));
  let el = $state();
  $effect(() => { active; el?.querySelector(".act")?.scrollIntoView({ block: "nearest" }); });
  // 沒在搜尋時（剛打開、切換系列），捲到目前的模型；在搜尋時從頭開始
  $effect(() => {
    groups;
    if (!el || active >= 0) return;
    const c = reveal && el.querySelector(".cur");
    if (c) c.scrollIntoView({ block: "nearest" }); else el.scrollTop = 0;
  });
</script>

<div class="list" id={listId} role="listbox" bind:this={el} aria-label="模型清單">
  {#each groups as g}
    {#if g.items.length}
      <div class="gh" role="presentation">{g.title}</div>
      {#each g.items as it}
        {@const i = flat.indexOf(it)}
        <div role="option" id="{listId}-{i}" aria-selected={it.id === current} class="opt" class:act={i === active} class:cur={it.id === current} tabindex="-1"
          onmousedown={e => e.preventDefault()} onclick={() => onpick(it)} onkeydown={() => {}}>
          <span class="id">{it.id}</span>
          {#if it.id === current}<span class="now">目前</span>{/if}
          {#if it.tags?.length}<span class="tags">{#each it.tags as t}<span class="tag {t.k}" title={t.title}>{t.text}</span>{/each}</span>{/if}
        </div>
      {/each}
    {/if}
  {/each}
  {#if !flat.length}<div class="empty">沒有符合的模型。按 Enter 直接用輸入的名稱載入。</div>{/if}
  {#if status}<div class="status">{status}</div>{/if}
</div>

<style>
  .list{max-height:min(420px,60vh);overflow:auto;overscroll-behavior:contain;padding:4px 0}
  .gh{font-size:var(--fs-meta);color:var(--muted);font-weight:500;padding:8px 12px 3px;position:sticky;top:-4px;background:var(--panel)}
  .opt{display:flex;gap:8px;align-items:center;padding:5px 12px;cursor:pointer;font-size:var(--fs-ui)}
  .opt:hover{background:var(--bg)}
  .opt.act{background:var(--bg);box-shadow:inset 2px 0 0 var(--fg)}
  .id{font-family:var(--font-mono);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;min-width:0;flex:1}
  .cur .id{font-weight:500}
  .now{flex:none;display:inline-flex;align-items:center;gap:6px;font-size:var(--fs-meta);color:var(--muted)}
  .now::before{content:"";width:6px;height:6px;border-radius:50%;background:var(--fg)}
  .tags{display:flex;gap:4px;flex:none}
  .tag{font-size:var(--fs-meta);border:1px solid var(--line);border-radius:var(--r-sm);padding:0 6px;color:var(--muted);white-space:nowrap}
  .tag.ex{color:var(--warn)}
  .empty,.status{font-size:var(--fs-label);color:var(--muted);padding:8px 12px}
  .status{border-top:1px solid var(--line)}
</style>
