<!-- 公式列表：「公式    說明」用兩個以上的空白分開 -->
<script>
  let { lines = [] } = $props();
  const rows = $derived(lines.map(f => { const m = f.match(/^(.*?\S)\s{2,}(\S.*)$/); return m ? [m[1], m[2]] : [f, ""]; }));
</script>

{#if rows.length}
  <div class="formula">
    {#each rows as [code, note]}<div><code>{code}</code>{#if note}<span>{note}</span>{/if}</div>{/each}
  </div>
{/if}

<style>
  .formula{background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:7px 9px;display:flex;flex-direction:column;gap:4px}
  code{font-family:var(--font-mono);font-size:.74rem;overflow-wrap:anywhere;display:block}
  span{display:block;color:var(--muted);font-size:.72rem}
</style>
