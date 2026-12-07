<!--
  計算圖的一個節點（遞迴）。節點種類：
    op  一個運算方塊        grp 可以展開的群組（repeat 時顯示 × N）
    res residual 包起來的序列  par 並排的分支
-->
<script>
  import { app, openTerm, ggufPattern } from "../lib/app.svelte.js";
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
  // GGUF：每個權重有自己的 ggml 型別（Q4_K_M 檔裡也有 Q6_K、F32…），用實際的；其他量化方式依規則判斷
  const qz = (p, sh) => app.ggufTypes ? (app.ggufTypes.get(ggufPattern(p))?.quant ? app.ggufTypes.get(ggufPattern(p)).dtype : null)
    : app.quant && quantizable(p, sh, app.quant) ? app.quant.short : null;
  // 說明只是權重形狀（例如 Embedding 的「152064 × 3584」）時不重複顯示，下面的權重已經寫了
  const subIsWeight = $derived(n.t === "op" && !!n.sub && !!n.w?.length && /^[\d\s×]+$/.test(n.sub)
    && n.w.some(([, sh]) => sh.join("") === n.sub.replace(/[\s×]/g, "")));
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
    {#if n.sub && !subIsWeight}<div class="sub">{n.sub}</div>{/if}
    {#if n.shape || n.w?.length}
      <!-- 下半部是資料：輸出形狀、權重形狀（等寬字），和上面的說明用細線分開 -->
      <div class="io">
        {#if n.shape}<div class="shp">→ {fmtShape(n.shape)}</div>{/if}
        {#if n.w?.length}<div class="w">{#each n.w as [p, sh]}{@const qq = qz(p, sh)}<span class:qw={qq} title={p + (qq ? `（${app.ggufTypes ? `GGUF ${qq}` : app.quant.label}）` : "")}>{p.split(".").pop()} {sh.join("×")}{#if qq}<b>{qq}</b>{/if}</span>{/each}</div>{/if}
      </div>
    {/if}
    {@render links()}
  </div>
{:else if n.t === "res"}
  <div class="res">
    <div class="dot"></div><div class="conn"></div>
    {@render seq(n.c, id, depth)}
    <div class="conn"></div><div class="plus">+</div>
    <span class="rlab">residual</span>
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
  .node{width:236px;border:1.5px solid var(--sh);background:var(--panel);border-radius:var(--r);padding:6px 10px 6px 14px;text-align:center;position:relative;
    box-shadow:inset 5px 0 0 var(--c, transparent)}
  .node .lbl{font-weight:500;font-size:.9rem;line-height:1.3}
  /* 上半：名稱 + 說明（一般字體）；下半：資料（等寬字），中間一條細線 */
  .node .sub{font-size:.74rem;color:var(--muted);line-height:1.4;margin-top:2px;text-wrap:balance}
  .node .io{margin:6px -10px 0 -9px;padding:5px 10px 0 9px;border-top:1px solid var(--line);display:flex;flex-direction:column;align-items:center;gap:4px}
  .node .lbl+.io{border-top:0;margin-top:2px;padding-top:0}
  .node .shp{font-family:var(--font-mono);font-size:.72rem;color:var(--fg);font-variant-numeric:tabular-nums}
  .node .w{display:flex;flex-wrap:wrap;justify-content:center;gap:3px}
  .node .w span{font-family:var(--font-mono);font-size:.68rem;border-radius:var(--r-sm);padding:0 5px;background:var(--bg);color:var(--muted);border:1px solid var(--line)}

  .node .w span.qw{border-color:var(--accent);color:var(--fg)}
  .node .w b{font-size:.6rem;color:var(--accent);margin-left:4px}
  .links{display:flex;flex-wrap:wrap;justify-content:center;gap:3px 8px;margin-top:4px;font-size:.7rem;color:var(--muted)}
  .gh .links{justify-content:flex-start;width:100%}
  .lk.in{color:var(--rope)} .lk.out{color:var(--emb)}
  .q{display:inline-grid;place-items:center;width:15px;height:15px;border-radius:50%;border:1px solid var(--line);background:var(--panel);
    color:var(--muted);font-size:.66rem;font-weight:500;margin-left:6px;vertical-align:1px;cursor:help;line-height:1}
  @media (pointer:coarse){ .q{position:relative;z-index:1} .q::after{content:"";position:absolute;inset:-12px} }
  .q:hover,.q:focus-visible{color:var(--fg);border-color:var(--fg)}

  .grp{border:1.5px solid var(--sh);border-radius:var(--r-lg);background:var(--panel)}
  .grp>.gh{display:block;width:236px;margin:0 auto;background:none;border:0;padding:6px 10px;text-align:center;border-radius:var(--r-lg)}
  .grp.open>.gh{width:100%;min-width:236px;text-align:left;display:flex;flex-wrap:wrap;gap:2px 10px;align-items:baseline;border-bottom:1px solid var(--line);border-radius:var(--r-lg) var(--r-lg) 0 0;padding:6px 12px}
  .gh .lbl{font-weight:500;font-size:.9rem}
  .gh .lbl::before{content:"";display:inline-block;width:.8em;height:.8em;margin-right:.3em;vertical-align:-.05em;background:var(--muted);-webkit-mask:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Cpath d='M6 4l4 4-4 4' fill='none' stroke='black' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'/%3E%3C/svg%3E") center/contain no-repeat;mask:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Cpath d='M6 4l4 4-4 4' fill='none' stroke='black' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'/%3E%3C/svg%3E") center/contain no-repeat;transition:transform .12s ease-out}
  .grp.open>.gh .lbl::before{transform:rotate(90deg)}
  .gh .rep{font-family:var(--font-mono);font-size:.75rem;font-weight:600;border-radius:var(--r-sm);padding:0 6px;background:var(--fg);color:var(--panel);margin-left:4px}
  /* 說明用一般字體，輸出形狀（meta）用等寬字並且墨色，兩者一眼分得開 */
  .gh .sub{font-size:.74rem;color:var(--muted)}
  .grp:not(.open) .gh .sub{display:block}
  .gh .meta{font-size:.72rem;font-family:var(--font-mono);color:var(--fg);font-variant-numeric:tabular-nums}
  .grp.open>.gh .meta{margin-left:auto}
  .grp:not(.open) .gh .meta{display:block;margin:5px -10px 0;padding-top:4px;border-top:1px solid var(--line)}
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
  .res::after{content:"";position:absolute;left:50%;right:8px;top:4px;bottom:12px;border:1.5px dashed var(--edge);border-left:0;border-radius:0 var(--r-lg) var(--r-lg) 0;pointer-events:none;z-index:0}
  .res>*{position:relative;z-index:1}
  .res .dot{width:8px;height:8px;border-radius:50%;background:var(--edge)}
  .res .plus{width:24px;height:24px;border-radius:50%;border:1.5px solid var(--fg);background:var(--panel);display:grid;place-items:center;font-size:16px;line-height:1}
  /* 直書的標籤放在右邊的虛線上（虛線在 right:8px，內容在 34px 以內），不會壓到方塊 */
  .res .rlab{position:absolute;right:1px;top:50%;transform:translateY(-50%);writing-mode:vertical-rl;font-size:.68rem;line-height:1;width:14px;
    color:var(--muted);letter-spacing:.02em;background:var(--panel);padding:4px 0;text-align:center}

  .par{--g:22px;display:flex;gap:var(--g);align-items:stretch;justify-content:safe center}
  .branch{flex:0 0 auto;min-width:200px;display:flex;flex-direction:column;align-items:center;position:relative}
  .par>.branch::before,.par>.branch::after{content:"";position:absolute;height:0;border-top:1.5px solid var(--edge);left:calc(var(--g) / -2);right:calc(var(--g) / -2)}
  .par>.branch::before{top:0} .par>.branch::after{bottom:0}
  .par>.branch:first-child::before,.par>.branch:first-child::after{left:50%}
  .par>.branch:last-child::before,.par>.branch:last-child::after{right:50%}
  .branch .blab{font-size:.7rem;color:var(--muted);background:var(--panel);padding:0 6px;margin:2px 0}
  .branch .stub{width:1.5px;height:10px;background:var(--edge)}
  .branch .fill{flex:1;width:1.5px;min-height:10px;background:var(--edge)}
</style>
