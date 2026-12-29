<!-- 架構細節：分區的 key / value 表；值裡的術語可以滑鼠移過去看說明 -->
<script>
  import RichText from "./RichText.svelte";
  import { splitMany } from "../lib/pages.svelte.js";
  let { sections } = $props();
  // 每一區裡同一個術語只標第一次
  const parts = $derived(sections.map(([, rows]) => splitMany(rows.map(r => r[1]))));
  // 很長的單一識別字（例如 Qwen3_5MoeForConditionalGeneration）：只在大寫字母前斷行，不從字中間切開
  const ident = v => typeof v === "string" && v.length > 24 && /^[A-Za-z0-9_]+$/.test(v) ? v.split(/(?=[A-Z][a-z])/) : null;
</script>

<div class="specs">
  {#each sections as [title, rows], si}
    <section>
      <h3>{title}</h3>
      <dl>{#each rows as [k], ri}<dt>{k}</dt><dd>{#if ident(rows[ri][1])}{#each ident(rows[ri][1]) as w, i}{#if i}<wbr />{/if}{w}{/each}{:else}<RichText parts={parts[si][ri]} />{/if}</dd>{/each}</dl>
    </section>
  {/each}
</div>

<style>
  .specs{columns:300px;column-gap:14px}
  section{break-inside:avoid;margin-bottom:14px}
  h3{margin:0 0 6px;font-size:var(--fs-body);font-weight:500;color:var(--fg);padding-bottom:4px;border-bottom:1px solid var(--line)}
  dl{margin:0;display:grid;grid-template-columns:fit-content(40%) minmax(0,1fr);gap:4px 12px;font-size:var(--fs-label);line-height:1.5}
  dt{color:var(--muted)}
  dd{margin:0;overflow-wrap:break-word;font-variant-numeric:tabular-nums}
</style>
