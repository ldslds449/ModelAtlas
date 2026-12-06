<!-- 架構細節：分區的 key / value 表；值裡的術語可以滑鼠移過去看說明 -->
<script>
  import RichText from "./RichText.svelte";
  import { splitMany } from "../lib/glossary.js";
  let { sections } = $props();
  // 每一區裡同一個術語只標第一次
  const parts = $derived(sections.map(([, rows]) => splitMany(rows.map(r => r[1]))));
</script>

<div class="specs">
  {#each sections as [title, rows], si}
    <section>
      <h3>{title}</h3>
      <dl>{#each rows as [k], ri}<dt>{k}</dt><dd><RichText parts={parts[si][ri]} /></dd>{/each}</dl>
    </section>
  {/each}
</div>

<style>
  .specs{columns:270px;column-gap:10px;margin-top:8px}
  section{background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:8px 12px;break-inside:avoid;margin-bottom:10px}
  h3{margin:0 0 4px;font-size:.78rem;font-weight:600;color:var(--muted);letter-spacing:.02em}
  dl{margin:0;display:grid;grid-template-columns:fit-content(42%) minmax(0,1fr);gap:2px 12px;font-size:.82rem}
  dt{color:var(--muted)}
  dd{margin:0;font-family:var(--font-mono);font-size:.78rem;overflow-wrap:anywhere}
</style>
