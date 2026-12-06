<!--
  計算圖的一個節點（遞迴）。節點種類：
    op  一個運算方塊        grp 可以展開的群組（repeat 時顯示 × N）
    res residual 包起來的序列  par 並排的分支
-->
<script>
  import { app, openTerm } from "../lib/app.svelte.js";
  import { paramsOf } from "../lib/model.js";
  import { fmtP, fmtShape } from "../lib/format.js";
  import { termForLabel } from "../lib/glossary.js";
  import { quantizable } from "../lib/quant.js";
  import GraphNode from "./GraphNode.svelte";

  let { n, id, depth = 0, vis = false } = $props();

  const open = $derived(n.t === "grp" && (app.open.has(id) ? app.open.get(id) : (app.mode === "all" || n.kind === "layer")));
  // 群組標題只顯示輸出維度；參數量放在 tooltip
  const meta = $derived(n.t === "grp" && n.shape ? "→ " + fmtShape(n.shape) : "");
  const ptip = $derived.by(() => {
    if (n.t !== "grp") return undefined;
    const p = paramsOf({ ...n, repeat: 1 });
    return p ? (n.repeat ? `每個 ${fmtP(p)} 參數 · 共 ${fmtP(p * n.repeat)}` : `${fmtP(p)} 參數`) : undefined;
  });
  const qz = (p, sh) => app.quant && quantizable(p, sh, app.quant);
  const term = $derived(n.t === "grp" || n.t === "op" ? termForLabel(n.label, app.spec, vis) : null);
</script>

{#snippet seq(children, sid, d, v = vis)}
  <div class="flow">
    {#each children as c, i}<div class="step"><GraphNode n={c} id={sid + "." + i} depth={d} vis={v} /></div>{/each}
  </div>
{/snippet}

{#snippet links()}
  {#if n.from?.length || n.to?.length}<div class="links">
    {#each n.from || [] as f}<span class="lk in" title="另外接收的輸入">⇠ {f}</span>{/each}
    {#each n.to || [] as f}<span class="lk out" title="輸出另外送到">⇢ {f}</span>{/each}
  </div>{/if}
{/snippet}

{#snippet termBtn()}
  {#if term}<span class="q" role="button" tabindex="0" title="說明：{term.name}" aria-label="說明：{term.name}"
    onclick={e => { e.stopPropagation(); openTerm(term.id); }}
    onkeydown={e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); e.stopPropagation(); openTerm(term.id); } }}>?</span>{/if}
{/snippet}

{#if n.t === "op"}
  <div class="node k-{n.kind || 'ew'}" data-gid={id}>
    <div class="lbl">{n.label}{@render termBtn()}</div>
    {#if n.sub}<div class="sub">{n.sub}</div>{/if}
    {#if n.shape}<div class="shp">→ {fmtShape(n.shape)}</div>{/if}
    {#if n.w?.length}<div class="w">{#each n.w as [p, sh]}{@const qq = qz(p, sh)}<span class:qw={qq} title={p + (qq ? `（${app.quant.label}）` : "")}>{p.split(".").pop()} {sh.join("×")}{#if qq}<b>{app.quant.short}</b>{/if}</span>{/each}</div>{/if}
    {@render links()}
  </div>
{:else if n.t === "res"}
  <div class="res">
    <div class="dot"></div><div class="conn"></div>
    {@render seq(n.c, id, depth)}
    <div class="conn"></div><div class="plus">+</div>
    <span class="rlab">RESIDUAL</span>
  </div>
{:else if n.t === "par" && n.b.length === 1}
  {@render seq(n.b[0].c, id + ".b0", depth)}
{:else if n.t === "par"}
  <div class="par">
    {#each n.b as b, i}
      <div class="branch">
        <div class="stub"></div>
        {#if b.label}<div class="blab">{b.label}</div>{/if}
        <div class="conn"></div>
        {@render seq(b.c, id + ".b" + i, depth, vis || b.label === "圖片")}
        <div class="fill"></div>
      </div>
    {/each}
  </div>
{:else if n.t === "grp" && n.root}
  {@render seq(n.c, id, depth)}
{:else if n.t === "grp"}
  <div class="grp k-{n.kind || 'ew'}" class:open data-gid={id}>
    <button type="button" class="gh" title={ptip} aria-expanded={open} onclick={() => app.open.set(id, !open)}>
      <span class="lbl">{n.label}</span>{#if n.repeat || n.badge}<span class="rep">{n.badge || "× " + n.repeat}</span>{/if}{@render termBtn()}
      {#if n.sub}<span class="sub">{n.sub}</span>{/if}
      {#if meta}<span class="meta">{meta}</span>{/if}
      {@render links()}
    </button>
    {#if open}<div class="body">{@render seq(n.c, id, depth + 1)}</div>{/if}
  </div>
{/if}

<style>
  /* safe center：子元素比容器寬時靠左對齊，不會被切到左邊捲不到的地方 */
  .flow{display:flex;flex-direction:column;align-items:safe center}
  .step{display:flex;flex-direction:column;align-items:safe center;width:100%}
  .step+.step::before,.conn{content:"";display:block;flex:none;margin:0 auto;width:10px;height:20px;
    background:linear-gradient(var(--edge),var(--edge)) center top/1.5px 14px no-repeat,
               conic-gradient(from -30deg at 50% 100%,var(--edge) 60deg,transparent 0) center bottom/10px 7px no-repeat}
  /* 左側 4px 色條（--c 由 app.css 的 .k-* 決定）：一眼看出是哪一類運算 */
  .node{width:236px;border:1.5px solid var(--sh);background:var(--panel);border-radius:7px;padding:6px 10px 6px 14px;text-align:center;position:relative;
    box-shadow:inset 5px 0 0 var(--c, transparent)}
  .node .lbl{font-weight:600;font-size:.9rem;line-height:1.3}
  .node .sub{font-size:.74rem;color:var(--muted);font-family:var(--font-mono);line-height:1.35;margin-top:1px}
  .node .shp{font-family:var(--font-mono);font-size:.72rem;color:var(--fg);opacity:.8;margin-top:3px}
  .node .w{display:flex;flex-wrap:wrap;justify-content:center;gap:3px;margin-top:4px}
  .node .w span{font-family:var(--font-mono);font-size:.68rem;border-radius:3px;padding:0 5px;background:var(--bg);color:var(--muted);border:1px solid var(--line)}

  .node .w span.qw{border-color:var(--accent);color:var(--fg)}
  .node .w b{font-size:.6rem;color:var(--accent);margin-left:4px}
  .links{display:flex;flex-wrap:wrap;justify-content:center;gap:3px 8px;margin-top:4px;font-size:.7rem;color:var(--muted)}
  .gh .links{justify-content:flex-start;width:100%}
  .lk.in{color:var(--rope)} .lk.out{color:var(--emb)}
  .q{display:inline-grid;place-items:center;width:15px;height:15px;border-radius:50%;border:1px solid var(--line);background:var(--panel);
    color:var(--muted);font-size:.66rem;font-weight:600;margin-left:6px;vertical-align:1px;cursor:help;line-height:1}
  .q:hover,.q:focus-visible{color:var(--accent);border-color:var(--accent)}

  .grp{border:1.5px solid var(--sh);border-radius:9px;background:var(--panel)}
  .grp>.gh{display:block;width:236px;margin:0 auto;background:none;border:0;padding:6px 10px;text-align:center;border-radius:8px}
  .grp.open>.gh{width:100%;min-width:236px;text-align:left;display:flex;flex-wrap:wrap;gap:2px 10px;align-items:baseline;border-bottom:1px solid var(--line);border-radius:8px 8px 0 0;padding:6px 12px}
  .gh .lbl{font-weight:600;font-size:.9rem}
  .gh .lbl::before{content:"▸ ";color:var(--muted);font-size:.8em}
  .grp.open>.gh .lbl::before{content:"▾ "}
  .gh .rep{font-family:var(--font-mono);font-size:.75rem;font-weight:600;border-radius:4px;padding:0 6px;background:var(--fg);color:var(--panel);margin-left:4px}
  .gh .sub{font-size:.74rem;color:var(--muted);font-family:var(--font-mono)}
  .grp:not(.open) .gh .sub{display:block}
  .gh .meta{font-size:.72rem;font-family:var(--font-mono);color:var(--muted)}
  .grp.open>.gh .meta{margin-left:auto}
  .grp:not(.open) .gh .meta{display:block;margin-top:2px}
  .grp>.body{padding:14px 14px 16px}
  .grp.k-emb{border-color:var(--emb)} .grp.k-attn{border-color:var(--attn)} .grp.k-mlp{border-color:var(--mlp)}
  .grp.k-norm{border-color:var(--norm)} .grp.k-rope{border-color:var(--rope)}
  .grp:not(.open).k-attn{background:var(--attn-bg)} .grp:not(.open).k-mlp{background:var(--mlp-bg)}
  .grp:not(.open).k-norm{background:var(--norm-bg)} .grp:not(.open).k-rope{background:var(--rope-bg)}
  .grp:not(.open):not(.k-layer){box-shadow:inset 5px 0 0 var(--c, transparent)}
  .grp.k-layer{border-style:dashed;border-color:var(--edge);background:transparent}
  .grp.k-layer.open>.body{padding-inline:18px}
  .grp:not(.open):hover{filter:brightness(.97)}

  .res{position:relative;display:flex;flex-direction:column;align-items:safe center;padding:0 34px}
  .res::after{content:"";position:absolute;left:50%;right:8px;top:4px;bottom:12px;border:1.5px dashed var(--edge);border-left:0;border-radius:0 10px 10px 0;pointer-events:none;z-index:0}
  .res>*{position:relative;z-index:1}
  .res .dot{width:8px;height:8px;border-radius:50%;background:var(--edge)}
  .res .plus{width:24px;height:24px;border-radius:50%;border:1.5px solid var(--fg);background:var(--panel);display:grid;place-items:center;font-size:16px;line-height:1}
  /* 直書的標籤放在右邊的虛線上（虛線在 right:8px，內容在 34px 以內），不會壓到方塊 */
  .res .rlab{position:absolute;right:2px;top:50%;transform:translateY(-50%);writing-mode:vertical-rl;font-size:.62rem;line-height:1;width:13px;
    color:var(--muted);letter-spacing:.08em;background:var(--panel);padding:4px 0;text-align:center}

  .par{--g:22px;display:flex;gap:var(--g);align-items:stretch;justify-content:safe center}
  .branch{flex:0 0 auto;min-width:200px;display:flex;flex-direction:column;align-items:center;position:relative}
  .par>.branch::before,.par>.branch::after{content:"";position:absolute;height:0;border-top:1.5px solid var(--edge);left:calc(var(--g) / -2);right:calc(var(--g) / -2)}
  .par>.branch::before{top:0} .par>.branch::after{bottom:0}
  .par>.branch:first-child::before,.par>.branch:first-child::after{left:50%}
  .par>.branch:last-child::before,.par>.branch:last-child::after{right:50%}
  .branch .blab{font-size:.7rem;letter-spacing:.06em;color:var(--muted);font-weight:600;background:var(--panel);padding:0 6px;margin:2px 0}
  .branch .stub{width:1.5px;height:10px;background:var(--edge)}
  .branch .fill{flex:1;width:1.5px;min-height:10px;background:var(--edge)}
</style>
