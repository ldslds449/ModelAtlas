<!--
  公式列表：「公式    說明」用兩個以上的空白分開。
  公式整行用 $...$ 包起來就用 LaTeX 排版（例如 "$\\mathrm{softmax}(QK^\\top/\\sqrt{d})V$    說明"），否則照原樣用等寬字。
  說明文字裡也可以夾 $...$。
-->
<script>
  import MathText from "./MathText.svelte";
  import { tex, splitMath, hasMath } from "../lib/math.js";
  let { lines = [] } = $props();
  // 整個公式是 $...$ 或 $$...$$ 時當成 LaTeX
  const latex = c => { const p = splitMath(c.trim()); return p.length === 1 && p[0].math != null ? p[0].math : null; };
  const rows = $derived(lines.map(f => { const m = f.match(/^(.*?\S)\s{2,}(\S.*)$/); return m ? [m[1], m[2]] : [f, ""]; }));
</script>

{#if rows.length}
  <div class="formula">
    {#each rows as [code, note]}
      {@const l = latex(code)}
      <div>{#if l != null}<div class="tex">{@html tex(l, true)}</div>{:else if hasMath(code)}<div class="mixed"><MathText text={code} /></div>{:else}<code>{code}</code>{/if}{#if note}<span><MathText text={note} /></span>{/if}</div>
    {/each}
  </div>
{/if}

<style>
  .formula{background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:7px 9px;display:flex;flex-direction:column;gap:6px}
  code{font-family:var(--font-mono);font-size:var(--fs-label);overflow-wrap:anywhere;display:block}
  span{display:block;color:var(--muted);font-size:var(--fs-label)}
  .mixed{font-size:var(--fs-label)}
  .tex{overflow-x:auto;overflow-y:hidden;padding:2px 0}
  .tex :global(.katex-display){margin:0;text-align:left}
  .tex :global(.katex-display > .katex){text-align:left}
  .tex{font-size:var(--fs-body)}
  .tex :global(.katex){font-size:1.1em}
</style>
