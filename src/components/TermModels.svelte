<!-- 用到某個技術的內建模型，依系列列出；點模型打開它的計算圖。資料在 lib/termModels.js -->
<script>
  import { loadPreset } from "../lib/app.svelte.js";
  import { MODELS } from "../lib/presets.js";
  let { name, use } = $props();
  const groups = $derived(use.groups.map(([title, at]) => [title, at.map(i => MODELS[i].id)]));
  // 模型多的系列先列 SHOWN 個，按「還有 N 個」在原地展開
  const SHOWN = 6;
  let open = $state(new Set());
  const show = t => { open = new Set([...open, t]); };
</script>

<section>
  <h2>用到 {name} 的內建模型<span>{use.n} 個</span></h2>
  <p>點模型看它的計算圖。只包含這個網站收錄的模型；結構相同的官方量化版不另外列，除非技術本身就是量化或檔案格式。</p>
  <dl>
    {#each groups as [title, ids]}
      {@const all = open.has(title) || ids.length <= SHOWN + 1}
      <dt>{title}<span>{ids.length}</span></dt>
      <dd>
        {#each all ? ids : ids.slice(0, SHOWN) as id (id)}<button type="button" title={id} onclick={() => loadPreset(id)}>{id.slice(id.indexOf("/") + 1)}</button>{/each}
        {#if !all}<button type="button" class="more" onclick={() => show(title)}>還有 {ids.length - SHOWN} 個</button>{/if}
      </dd>
    {/each}
  </dl>
</section>

<style>
  section{border:1px solid var(--line);background:var(--panel);border-radius:var(--r-lg);padding:14px 20px}
  h2{margin:0;font-size:var(--fs-title);font-weight:600}
  h2 span{margin-left:8px;font-size:var(--fs-label);font-weight:400;color:var(--muted)}
  p{margin:4px 0 0;color:var(--muted);font-size:var(--fs-label);line-height:1.6}
  dl{display:grid;grid-template-columns:minmax(90px,max-content) minmax(0,1fr);gap:8px 16px;margin:12px 0 0}
  dt{font-size:var(--fs-label);color:var(--muted);line-height:1.7}
  dt span{margin-left:6px;font-size:var(--fs-meta);font-variant-numeric:tabular-nums}
  dd{margin:0;display:flex;flex-wrap:wrap;gap:2px 14px;min-width:0}
  button{all:unset;cursor:pointer;font-family:var(--font-mono);font-size:var(--fs-label);line-height:1.7;overflow-wrap:anywhere;text-decoration:underline;text-decoration-color:var(--edge);text-underline-offset:3px}
  button:hover{text-decoration-color:currentColor}
  button:focus-visible{outline:2px solid var(--accent);outline-offset:2px;border-radius:var(--r-sm)}
  .more{font-family:inherit;color:var(--muted)}
  @media (max-width:820px){ section{padding:12px 14px} dl{grid-template-columns:minmax(0,1fr);gap:2px} dd{margin-bottom:8px} }
</style>
