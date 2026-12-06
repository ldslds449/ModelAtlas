<!-- 模型選單的清單（分組、鍵盤選取的高亮由上層控制） -->
<script>
  let { groups, active = -1, onpick, status = "" , listId } = $props();
  let flat = $derived(groups.flatMap(g => g.items));
  let el = $state();
  $effect(() => { active; el?.querySelector(".act")?.scrollIntoView({ block: "nearest" }); });
</script>

<div class="list" id={listId} role="listbox" bind:this={el} aria-label="模型清單">
  {#each groups as g}
    {#if g.items.length}
      <div class="gh" role="presentation">{g.title}</div>
      {#each g.items as it}
        {@const i = flat.indexOf(it)}
        <div role="option" id="{listId}-{i}" aria-selected={i === active} class="opt" class:act={i === active} tabindex="-1"
          onmousedown={e => e.preventDefault()} onclick={() => onpick(it)} onkeydown={() => {}}>
          <span class="id">{it.id}</span>
          {#if it.tags?.length}<span class="tags">{#each it.tags as t}<span class="tag {t.k}">{t.text}</span>{/each}</span>{/if}
        </div>
      {/each}
    {/if}
  {/each}
  {#if !flat.length}<div class="empty">沒有符合的模型。按 Enter 直接用輸入的名稱載入。</div>{/if}
  {#if status}<div class="status">{status}</div>{/if}
</div>

<style>
  .list{max-height:min(420px,60vh);overflow:auto;overscroll-behavior:contain;padding:4px 0}
  .gh{font-size:.7rem;color:var(--muted);font-weight:600;letter-spacing:.04em;padding:8px 12px 3px;position:sticky;top:-4px;background:var(--panel)}
  .opt{display:flex;gap:8px;align-items:center;padding:5px 12px;cursor:pointer;font-size:.86rem}
  .opt:hover{background:var(--bg)}
  .opt.act{background:color-mix(in srgb,var(--accent) 14%,var(--panel))}
  .id{font-family:var(--font-mono);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;min-width:0;flex:1}
  .tags{display:flex;gap:4px;flex:none}
  .tag{font-size:.68rem;border:1px solid var(--line);border-radius:4px;padding:0 5px;color:var(--muted);white-space:nowrap}
  .tag.mod{border-style:dashed}
  .tag.image,.tag.video{color:var(--rope);border-color:var(--rope)}
  .tag.audio{color:var(--accent);border-color:var(--accent)}
  .tag.q{color:var(--fg)}
  .tag.tr{color:var(--norm);border-color:var(--norm)}
  .tag.ex{color:var(--warn);border-color:var(--warn)}
  .empty,.status{font-size:.78rem;color:var(--muted);padding:8px 12px}
  .status{border-top:1px solid var(--line)}
</style>
