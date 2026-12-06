<!--
  記憶體計算機（摘要卡「參數與記憶體」分頁）。
  左邊是設定（選項少的用分段按鈕、長度用滑桿 + 常用長度、batch 用 −/+），右邊即時顯示結果：
  合計、各部分的比例條、常見顯示卡容量放不放得下。
  權重格式在摘要卡最上面的「精度」選（先選模型、再選精度），這裡只收結果：w = 權重 bytes、wLabel = 說明。
  kv：架構的 kv(s) 明細（lib/kvcache.js）：cache 每組 KV 層（sliding window 層有 window）、state 固定大小的狀態
  下面「怎麼算的」逐項列出算式，數字和上面的合計是同一份計算。
-->
<script>
  import { fmtBytes } from "../lib/format.js";
  import { kvAt, kvNoWindow, tokensOf } from "../lib/kvcache.js";

  let { w, wLabel, wHow = "", kv, maxPos, moe = false } = $props();

  const GB = 1024 ** 3;
  let kvBits = $state(16), batch = $state(1);

  // context 長度：1K 到模型支援的最大長度，刻度是 2 的次方；預設 32K（模型支援的話）
  const max = $derived(maxPos || 131072);
  const steps = $derived.by(() => { const out = []; for (let n = 1024; n < max; n *= 2) out.push(n); out.push(max); return out; });
  let ctxSet = $state(null);
  const ctx = $derived(ctxSet && ctxSet <= max ? ctxSet : Math.min(32768, max));
  const ci = $derived(Math.max(0, steps.findIndex(n => n >= ctx)));
  const quick = $derived([...new Set([4096, 32768, 131072].filter(n => n < max).concat(max))]);

  const hasKv = $derived(!!kv?.cache?.length);
  const kvBytes = $derived(kvBits / 8);
  const kvB = $derived(kvAt(kv, ctx, kvBytes, batch));
  const st = $derived((kv?.stateTotal || 0) * batch);
  const noWin = $derived(kvNoWindow(kv, ctx, kvBytes, batch));
  const n = v => Number.isInteger(v) ? v.toLocaleString("en-US") : v.toLocaleString("en-US", { maximumFractionDigits: 1 });
  const bt = $derived(batch > 1 ? ` × batch ${batch}` : "");
  // 額外開銷粗估：框架本身、暫存的 activation。取 1 GB 或權重的 10%，取大的
  const extra = $derived(Math.max(1 * GB, w * 0.1));
  const total = $derived(w + kvB + st + extra);
  const GPUS = [8, 12, 16, 24, 32, 48, 80];
  const fmtCtx = n => n >= 1024 ? `${Math.round(n / 1024)}K` : String(n);
  const parts = $derived([
    { k: "權重", v: w, c: "w", note: wLabel },
    ...(hasKv ? [{ k: "KV cache", v: kvB, c: "kv", note: `${fmtCtx(ctx)} × ${batch}` }] : []),
    ...(st ? [{ k: "線性 attention 狀態", v: st, c: "st", note: "固定大小，不隨長度增加" }] : []),
    { k: "額外開銷", v: extra, c: "ex", note: "粗估" }]);
</script>

{#snippet seg(opts, cur, set, label)}
  <div class="seg" role="radiogroup" aria-label={label}>
    {#each opts as o}
      <button type="button" role="radio" aria-checked={cur === o.v} title={o.title} onclick={() => set(o.v)}>{o.l}{#if o.mark}<i class="dot" title="目前這個模型的格式"></i>{/if}</button>
    {/each}
  </div>
{/snippet}

<div class="calc">
  <div class="form">
    {#if hasKv}
      <div class="f">
        <span class="fl">Context 長度 <b class="val">{fmtCtx(ctx)} tokens</b></span>
        <input type="range" min="0" max={steps.length - 1} step="1" value={ci} oninput={e => (ctxSet = steps[+e.currentTarget.value])}
          aria-label="Context 長度" aria-valuetext="{fmtCtx(ctx)} tokens" />
        <div class="quick">
          {#each quick as n}<button type="button" class="qk" aria-pressed={ctx === n} onclick={() => (ctxSet = n)}>{fmtCtx(n)}{n === max ? "（最大）" : ""}</button>{/each}
        </div>
      </div>

      <div class="row2">
        <div class="f">
          <span class="fl">Batch</span>
          <div class="step" role="group" aria-label="同時處理的序列數">
            <button type="button" aria-label="減少" disabled={batch <= 1} onclick={() => (batch = Math.max(1, batch / 2))}>−</button>
            <output aria-live="polite">{batch}</output>
            <button type="button" aria-label="增加" disabled={batch >= 256} onclick={() => (batch = Math.min(256, batch * 2))}>+</button>
          </div>
          <span class="fh">同時處理幾個請求</span>
        </div>
        <div class="f">
          <span class="fl">KV cache 精度</span>
          {@render seg([{ v: 16, l: "BF16" }, { v: 8, l: "FP8" }], kvBits, v => (kvBits = v), "KV cache 精度")}
        </div>
      </div>
    {/if}
  </div>

  <div class="res">
    <div class="tot"><span class="tl">大約需要</span><span class="tv">{fmtBytes(total)}</span></div>
    <div class="bar" aria-hidden="true">{#each parts as p}<span class="b {p.c}" style:flex-grow={p.v}></span>{/each}</div>
    <ul class="legend">
      {#each parts as p}<li><i class="sw {p.c}"></i><span class="lk">{p.k}</span><span class="ln">{p.note}</span><span class="lv">{fmtBytes(p.v)}</span></li>{/each}
    </ul>
    <div class="gpus" aria-label="放得進單張顯示卡嗎">
      <span class="gl">單張顯示卡</span>
      {#each GPUS as g}{@const ok = total <= g * GB}
        <span class="gpu" class:ok title={ok ? `${g} GB 放得下，剩 ${fmtBytes(g * GB - total)}` : `${g} GB 不夠，還差 ${fmtBytes(total - g * GB)}`}>{ok ? "✓" : "✗"} {g} GB</span>
      {/each}
    </div>
  </div>
</div>
<details class="how">
  <summary>怎麼算的（逐項算式）</summary>
  <ol class="hw">
    <li>
      <div class="hh"><i class="sw w"></i><b>權重</b><span class="hv">{fmtBytes(w)}</span></div>
      <div class="hf">{wHow || wLabel}</div>
    </li>
    {#each kv?.cache || [] as g}{@const tk = tokensOf(g, ctx)}
      <li>
        <div class="hh"><i class="sw kv"></i><b>KV cache · {g.name}</b>{#if g.window}<span class="tag">window {n(g.window)}</span>{/if}
          <span class="hv">{fmtBytes(g.layers * g.elems * kvBytes * tk * batch)}</span></div>
        <div class="hf mono">{g.layers} 層 × {n(g.elems)} 個數 × {kvBytes} bytes（{kvBits === 16 ? "BF16" : "FP8"}）× {n(tk)} token{bt}</div>
        <div class="hx">每層每 token 存 {n(g.elems)} 個數 = {g.what}。
          {#if g.window}{ctx > g.window ? `sliding window 層只保留最近 ${n(g.window)} 個 token，context ${fmtCtx(ctx)} 比 window 長，所以只算 ${n(g.window)} 個。` : `context ${fmtCtx(ctx)} 還沒超過 window ${n(g.window)}，所以和一般層一樣全部存。`}
          {:else}每個 token 都要存，隨 context 線性增加。{/if}</div>
      </li>
    {/each}
    {#each kv?.state || [] as g}
      <li>
        <div class="hh"><i class="sw st"></i><b>{g.name}</b><span class="hv">{fmtBytes(g.layers * g.bytes * batch)}</span></div>
        <div class="hf mono">{g.layers} 層 × {fmtBytes(g.bytes)}{bt}</div>
        <div class="hx">每層 = {g.what}。大小固定，不管 context 多長都一樣，也不受 KV cache 精度影響。</div>
      </li>
    {/each}
    <li>
      <div class="hh"><i class="sw ex"></i><b>額外開銷</b><span class="hv">{fmtBytes(extra)}</span></div>
      <div class="hf mono">max(1 GB, 權重 × 10%)</div>
      <div class="hx">框架本身、CUDA context、計算中暫存的 activation。實際值看推論框架和設定，這裡只是粗估。</div>
    </li>
    <li class="sum"><div class="hh"><b>合計</b><span class="hv">{fmtBytes(total)}</span></div></li>
  </ol>
  {#if hasKv && noWin > kvB}
    <p class="cmp">對照：如果 sliding window 層也存完整的 {fmtCtx(ctx)} context，KV cache 會是 {fmtBytes(noWin)}；sliding window 省下 {fmtBytes(noWin - kvB)}。</p>
  {/if}
  {#if kv?.full && kv?.stateTotal}
    <p class="cmp">對照：如果全部 {kv.La + kv.Lg} 層都是一般 attention（沒有 linear attention），KV cache 會是 {fmtBytes(kv.full * (kvBytes / 2) * ctx * batch)}。</p>
  {/if}
  {#each kv?.notes || [] as t}<p class="cmp warn">{t}</p>{/each}
</details>
<p class="note">估算的是記憶體，放得下不代表跑得快。額外開銷（框架、暫存的 activation）取 1 GB 或權重的 10%，取大的。{moe ? "MoE 的所有 expert 都要放進記憶體，即使每個 token 只用幾個。" : ""}{hasKv ? "" : "這個架構沒有 KV cache 的估算。"}</p>

<style>
  .calc{display:grid;grid-template-columns:minmax(0,1fr);gap:14px;border:1px solid var(--line);border-radius:8px;padding:12px 14px;background:var(--bg)}
  @media (min-width:760px){ .calc{grid-template-columns:minmax(0,1.1fr) minmax(0,1fr);gap:24px} .res{border-left:1px solid var(--line);padding-left:24px} }
  .form{display:flex;flex-direction:column;gap:14px;min-width:0}
  .f{display:flex;flex-direction:column;gap:6px;min-width:0}
  .fl{font-size:.76rem;font-weight:600;color:var(--muted);display:flex;align-items:baseline;gap:8px}
  .val{color:var(--fg);font-size:.86rem;font-variant-numeric:tabular-nums}
  .fh{font-size:.72rem;color:var(--muted)}
  .row2{display:flex;flex-wrap:wrap;gap:14px 28px}

  .seg{display:inline-flex;flex-wrap:nowrap;overflow-x:auto;border:1px solid var(--line);border-radius:7px;overflow:hidden;background:var(--panel);width:fit-content;max-width:100%}
  .seg button{all:unset;cursor:pointer;padding:4px clamp(7px,2.2vw,11px);white-space:nowrap;font-size:.8rem;color:var(--muted);position:relative;font-variant-numeric:tabular-nums}
  .seg button + button{border-left:1px solid var(--line)}
  .seg button:hover{color:var(--fg)}
  .seg button[aria-checked=true]{background:var(--accent);color:var(--accent-fg);font-weight:600}
  .seg button:focus-visible{outline:2px solid var(--accent);outline-offset:-2px}
  .dot{display:inline-block;width:5px;height:5px;border-radius:50%;background:currentColor;margin-left:5px;vertical-align:middle}

  input[type=range]{width:100%;max-width:340px;accent-color:var(--accent);margin:0}
  .quick{display:flex;flex-wrap:wrap;gap:4px}
  .qk{all:unset;cursor:pointer;font-size:.74rem;padding:1px 9px;border:1px solid var(--line);border-radius:999px;color:var(--muted);background:var(--panel)}
  .qk:hover{color:var(--fg)}
  .qk[aria-pressed=true]{border-color:var(--accent);color:var(--accent)}
  .qk:focus-visible{outline:2px solid var(--accent)}

  .step{display:inline-flex;align-items:stretch;border:1px solid var(--line);border-radius:7px;overflow:hidden;background:var(--panel);width:fit-content}
  .step button{all:unset;cursor:pointer;width:30px;text-align:center;color:var(--fg)}
  .step button:disabled{opacity:.35;cursor:default}
  .step button:hover:not(:disabled){background:var(--bg)}
  .step button:focus-visible{outline:2px solid var(--accent);outline-offset:-2px}
  .step output{min-width:2.6em;text-align:center;padding:4px 0;font-family:var(--font-mono);font-size:.86rem;border-inline:1px solid var(--line)}

  .res{display:flex;flex-direction:column;gap:10px;min-width:0}
  .tot{display:flex;align-items:baseline;gap:10px}
  .tl{font-size:.76rem;font-weight:600;color:var(--muted)}
  .tv{font-family:var(--font-mono);font-size:1.5rem;font-weight:600;font-variant-numeric:tabular-nums}
  .bar{display:flex;height:10px;border-radius:5px;overflow:hidden;background:var(--panel);gap:2px}
  .b{min-width:3px}
  .w{background:var(--emb)} .kv{background:var(--attn)} .st{background:var(--norm)} .ex{background:var(--sh)}
  .legend{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:3px;font-size:.8rem}
  .legend li{display:grid;grid-template-columns:12px auto 1fr auto;gap:8px;align-items:baseline}
  .sw{width:10px;height:10px;border-radius:3px;align-self:center}
  .ln{color:var(--muted);font-size:.72rem}
  .lv{font-family:var(--font-mono);font-variant-numeric:tabular-nums;text-align:right}
  .gpus{display:flex;flex-wrap:wrap;gap:5px;align-items:center;font-size:.76rem;padding-top:8px;border-top:1px solid var(--line)}
  .gl{color:var(--muted);margin-right:4px;font-weight:600}
  .gpu{border:1px solid var(--line);border-radius:999px;padding:0 8px;color:var(--muted);font-variant-numeric:tabular-nums}
  .gpu.ok{border-color:var(--ok);color:var(--ok)}
  .note{margin:0;font-size:.72rem;color:var(--muted)}
  .how{border:1px solid var(--line);border-radius:8px;padding:6px 14px;background:var(--bg);font-size:.8rem}
  .how summary{cursor:pointer;font-weight:600;color:var(--fg);padding:2px 0}
  .how[open] summary{margin-bottom:6px}
  .hw{list-style:none;margin:0;padding:0;display:flex;flex-direction:column}
  .hw li{padding:7px 0;border-top:1px solid var(--line);display:flex;flex-direction:column;gap:2px;min-width:0}
  .hh{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
  .hh .sw{flex:none}
  .hv{margin-left:auto;font-family:var(--font-mono);font-variant-numeric:tabular-nums;font-weight:600}
  .tag{font-size:.7rem;border:1px solid var(--line);border-radius:999px;padding:0 7px;color:var(--muted)}
  .hf{color:var(--fg);padding-left:18px;overflow-wrap:anywhere}
  .hf.mono{font-family:var(--font-mono);font-size:.76rem}
  .hx{color:var(--muted);font-size:.74rem;padding-left:18px}
  .sum{border-top:2px solid var(--line) !important}
  .cmp{margin:6px 0 2px;font-size:.76rem;color:var(--muted)}
  .cmp.warn{color:var(--warn)}
</style>
