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
  import { kvNoWindow, tokensOf, memEstimate } from "../lib/kvcache.js";
  import { app } from "../lib/app.svelte.js";
  import { radios } from "../lib/radios.js";

  let { w, wLabel, wHow = "", kv, maxPos, moe = false, alts = [], curBpw = 16 } = $props();

  const GB = 1024 ** 3;
  // 設定放在 app.mem，摘要卡上的「執行約需」用同一份
  const m = $derived(memEstimate(w, kv, maxPos, app.mem));
  const kvBits = $derived(app.mem.kvBits), batch = $derived(app.mem.batch);

  // context 長度：1K 到模型支援的最大長度，刻度是 2 的次方；預設 32K（模型支援的話）
  const max = $derived(m.max);
  const steps = $derived.by(() => { const out = []; for (let n = 1024; n < max; n *= 2) out.push(n); out.push(max); return out; });
  const ctx = $derived(m.ctx);
  const ci = $derived(Math.max(0, steps.findIndex(n => n >= ctx)));
  const quick = $derived([...new Set([4096, 32768, 131072].filter(n => n < max).concat(max))]);

  const hasKv = $derived(!!kv?.cache?.length);
  const kvBytes = $derived(kvBits / 8);
  const kvB = $derived(m.kvB);
  const st = $derived(m.st);
  const noWin = $derived(kvNoWindow(kv, ctx, kvBytes, batch));
  const n = v => Number.isInteger(v) ? v.toLocaleString("en-US") : v.toLocaleString("en-US", { maximumFractionDigits: 1 });
  const bt = $derived(batch > 1 ? ` × batch ${batch}` : "");
  const extra = $derived(m.extra);
  const total = $derived(m.total);
  const GPUS = [8, 12, 16, 24, 32, 48, 80];
  // 單張最大的卡也放不下時，給出下一步：要幾張（張量平行通常用 2 的次方張），或換哪個精度單張就放得下
  const BIG = GPUS.at(-1);
  const cards = $derived(total <= BIG * GB ? 1 : 2 ** Math.ceil(Math.log2(total / (BIG * GB))));
  const fitAlt = $derived(cards > 1 ? alts.filter(a => a.bpw < curBpw - 0.01 && a.total <= BIG * GB).sort((a, b) => b.bpw - a.bpw)[0] : null);
  const fmtCtx = n => n >= 1024 ? `${Math.round(n / 1024)}K` : String(n);
  const parts = $derived([
    { k: "Weights", v: w, c: "w", note: wLabel },
    ...(hasKv ? [{ k: "KV cache", v: kvB, c: "kv", note: `${fmtCtx(ctx)} × ${batch}` }] : []),
    ...(st ? [{ k: "Linear attention state", v: st, c: "st", note: "固定大小，不隨長度增加" }] : []),
    { k: "Overhead", v: extra, c: "ex", note: "粗估" }]);
  // 記憶體項目的名稱一律用英文（架構檔給的 KV / 狀態分組名稱在這裡轉）
  const EN_GROUP = { "Gated DeltaNet 卷積狀態": "Gated DeltaNet conv state", "Gated DeltaNet 遞迴狀態": "Gated DeltaNet recurrent state",
    "QSA indexer 的壓縮 key": "QSA indexer compressed keys" };
  const en = name => EN_GROUP[name] ?? name.replace(/ 層$/, " layers");
</script>

{#snippet seg(opts, cur, set, label)}
  <div class="seg" role="radiogroup" aria-label={label} {@attach radios}>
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
        <input type="range" min="0" max={steps.length - 1} step="1" value={ci} oninput={e => (app.mem.ctx = steps[+e.currentTarget.value])}
          aria-label="Context 長度" aria-valuetext="{fmtCtx(ctx)} tokens" />
        <div class="seg quick" role="group" aria-label="常用 context 長度">
          {#each quick as n}<button type="button" aria-pressed={ctx === n} onclick={() => (app.mem.ctx = n)}>{fmtCtx(n)}{n === max ? "（最大）" : ""}</button>{/each}
        </div>
      </div>

      <div class="row2">
        <div class="f">
          <span class="fl">Batch</span>
          <div class="step" role="group" aria-label="同時處理的序列數">
            <button type="button" aria-label="減少" disabled={batch <= 1} onclick={() => (app.mem.batch = Math.max(1, batch / 2))}>−</button>
            <output aria-live="polite">{batch}</output>
            <button type="button" aria-label="增加" disabled={batch >= 256} onclick={() => (app.mem.batch = Math.min(256, batch * 2))}>+</button>
          </div>
          
        </div>
        <div class="f">
          <span class="fl">KV cache 精度</span>
          {@render seg([{ v: 16, l: "BF16" }, { v: 8, l: "FP8" }], kvBits, v => (app.mem.kvBits = v), "KV cache 精度")}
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
      <span class="gl">單張顯示卡放得下</span>
      {#each GPUS as g}{@const ok = total <= g * GB}
        <span class="gpu" class:ok title={ok ? `${g} GB 放得下，剩 ${fmtBytes(g * GB - total)}` : `${g} GB 不夠，還差 ${fmtBytes(total - g * GB)}`}>{g} GB<span class="sr">{ok ? "，放得下" : "，不夠"}</span></span>
      {/each}
    </div>
    {#if cards > 1}
      <p class="fit">單張 {BIG} GB 不夠：大約要 <b class="mono" title="權重和 KV cache 平均切到每張卡，張量平行通常用 2 的次方張；每張卡各自還有一份額外開銷，實際可能更多">{cards > 8 ? `超過 8 × ${BIG} GB` : `${cards} × ${BIG} GB`}</b>{#if fitAlt}，或換成 <button type="button" class="alt" onclick={() => (app.precision = fitAlt.id)}>{fitAlt.l}</button>（{fmtBytes(fitAlt.total)}）單張就放得下{/if}。</p>
    {/if}
  </div>
</div>
<details class="how">
  <summary>算式</summary>
  <ol class="hw">
    <li>
      <div class="hh"><i class="sw w"></i><b>Weights</b><span class="hv">{fmtBytes(w)}</span></div>
      <div class="hf">{wHow || wLabel}</div>
    </li>
    {#each kv?.cache || [] as g}{@const tk = tokensOf(g, ctx)}
      <li>
        <div class="hh"><i class="sw kv"></i><b>KV cache · {en(g.name)}</b>{#if g.window}<span class="tag">window {n(g.window)}</span>{/if}
          <span class="hv">{fmtBytes(g.layers * g.elems * kvBytes * tk * batch)}</span></div>
        <div class="hf mono">{g.layers} 層 × {n(g.elems)} 個數 × {kvBytes} bytes（{kvBits === 16 ? "BF16" : "FP8"}）× {n(tk)} token{bt}</div>
        <div class="hx">每層每 token 存 {n(g.elems)} 個數 = {g.what}。
          {#if g.window}{ctx > g.window ? `sliding window 層只保留最近 ${n(g.window)} 個 token，context ${fmtCtx(ctx)} 比 window 長，所以只算 ${n(g.window)} 個。` : `context ${fmtCtx(ctx)} 還沒超過 window ${n(g.window)}，所以和一般層一樣全部存。`}
          {:else}每個 token 都要存，隨 context 線性增加。{/if}</div>
      </li>
    {/each}
    {#each kv?.state || [] as g}
      <li>
        <div class="hh"><i class="sw st"></i><b>{en(g.name)}</b><span class="hv">{fmtBytes(g.layers * g.bytes * batch)}</span></div>
        <div class="hf mono">{g.layers} 層 × {fmtBytes(g.bytes)}{bt}</div>
        <div class="hx">每層 = {g.what}。大小固定，不管 context 多長都一樣，也不受 KV cache 精度影響。</div>
      </li>
    {/each}
    <li>
      <div class="hh"><i class="sw ex"></i><b>Overhead</b><span class="hv">{fmtBytes(extra)}</span></div>
      <div class="hf mono">max(1 GB, weights × 10%)</div>
      <div class="hx">框架本身、CUDA context、計算中暫存的 activation。實際值看推論框架和設定，這裡只是粗估。</div>
    </li>
    <li class="sum"><div class="hh"><b>Total</b><span class="hv">{fmtBytes(total)}</span></div></li>
  </ol>
  {#if hasKv && noWin > kvB}
    <p class="cmp">對照：如果 sliding window 層也存完整的 {fmtCtx(ctx)} context，KV cache 會是 {fmtBytes(noWin)}；sliding window 省下 {fmtBytes(noWin - kvB)}。</p>
  {/if}
  {#if kv?.full && kv?.stateTotal}
    <p class="cmp">對照：如果全部 {kv.La + kv.Lg} 層都是一般 attention（沒有 linear attention），KV cache 會是 {fmtBytes(kv.full * (kvBytes / 2) * ctx * batch)}。</p>
  {/if}
  {#each kv?.notes || [] as t}<p class="cmp warn">{t}</p>{/each}
</details>
<p class="note">估算的是記憶體，放得下不代表跑得快。Overhead（框架、暫存的 activation）取 1 GB 或權重的 10%，取大的。{moe ? "MoE 的所有 expert 都要放進記憶體，即使每個 token 只用幾個。" : ""}{hasKv ? "" : "這個架構沒有 KV cache 的估算。"}</p>

<style>
  .calc{display:grid;grid-template-columns:minmax(0,1fr);gap:16px}
  @media (min-width:760px){ .calc{grid-template-columns:minmax(0,1.1fr) minmax(0,1fr);gap:24px} .res{border-left:1px solid var(--line);padding-left:24px} }
  .form{display:flex;flex-direction:column;gap:14px;min-width:0}
  .f{display:flex;flex-direction:column;gap:6px;min-width:0}
  .fl{font-size:var(--fs-label);font-weight:500;color:var(--muted);display:flex;align-items:baseline;gap:8px}
  .val{color:var(--fg);font-size:var(--fs-ui);font-variant-numeric:tabular-nums}
  .fh{font-size:var(--fs-meta);color:var(--muted)}
  .row2{display:flex;flex-wrap:wrap;gap:14px 28px}

  .dot{display:inline-block;width:5px;height:5px;border-radius:50%;background:currentColor;margin-left:5px;vertical-align:middle}

  input[type=range]{width:100%;max-width:340px;accent-color:var(--accent);margin:0}
  .quick{align-self:flex-start}

  .step{display:inline-flex;align-items:stretch;border:1px solid var(--line);border-radius:var(--r);overflow:hidden;background:var(--panel);width:fit-content}
  .step button{all:unset;cursor:pointer;width:30px;text-align:center;color:var(--fg)}
  .step button:disabled{opacity:.35;cursor:default}
  .step button:hover:not(:disabled){background:var(--bg)}
  .step button:focus-visible{outline:2px solid var(--accent);outline-offset:-2px}
  .step output{min-width:2.6em;text-align:center;padding:4px 0;font-family:var(--font-mono);font-size:var(--fs-ui);border-inline:1px solid var(--line)}

  .res{display:flex;flex-direction:column;gap:10px;min-width:0}
  .tot{display:flex;align-items:baseline;gap:10px}
  .tl{font-size:var(--fs-label);font-weight:500;color:var(--muted)}
  .tv{font-family:var(--font-mono);font-size:var(--fs-display);font-weight:500;font-variant-numeric:tabular-nums}
  .bar{display:flex;height:10px;border-radius:var(--r-sm);overflow:hidden;background:var(--panel);gap:2px}
  .b{min-width:3px}
  .w{background:var(--emb)} .kv{background:var(--attn)} .st{background:var(--norm)} .ex{background:var(--sh)}
  .legend{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:3px;font-size:var(--fs-label)}
  .legend li{display:grid;grid-template-columns:12px auto 1fr auto;gap:8px;align-items:baseline}
  .sw{width:10px;height:10px;border-radius:var(--r-xs);align-self:center}
  .ln{color:var(--muted);font-size:var(--fs-meta)}
  .lv{font-family:var(--font-mono);font-variant-numeric:tabular-nums;text-align:right}
  .gpus{display:flex;flex-wrap:wrap;gap:5px;align-items:center;font-size:var(--fs-label);padding-top:8px;border-top:1px solid var(--line)}
  .gl{color:var(--muted);margin-right:4px}
  .gpu{font-family:var(--font-mono);color:var(--muted);font-variant-numeric:tabular-nums;text-decoration:line-through;text-decoration-color:color-mix(in srgb,var(--muted) 60%,transparent);margin-right:6px}
  .gpu.ok{color:var(--fg);text-decoration:none}
  .fit{margin:0;font-size:var(--fs-label);color:var(--muted);line-height:1.6}
  .fit b{color:var(--fg);font-weight:500;font-variant-numeric:tabular-nums}
  .alt{all:unset;cursor:pointer;font-family:var(--font-mono);color:var(--fg);text-decoration:underline;text-decoration-color:var(--line);text-underline-offset:3px}
  .alt:hover{text-decoration-color:currentColor}
  .alt:focus-visible{outline:2px solid var(--accent);outline-offset:2px;border-radius:var(--r-sm)}
  .sr{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}
  .note{margin:0;font-size:var(--fs-meta);color:var(--muted)}
  .how{border-top:1px solid var(--line);padding-top:8px;font-size:var(--fs-label)}
  .how summary{cursor:pointer;color:var(--muted);padding:2px 0;width:fit-content}
  .how summary:hover{color:var(--fg)}
  .how[open] summary{margin-bottom:6px}
  .hw{list-style:none;margin:0;padding:0;display:flex;flex-direction:column}
  .hw li{padding:7px 0;border-top:1px solid var(--line);display:flex;flex-direction:column;gap:2px;min-width:0}
  .hh{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
  .hh .sw{flex:none}
  .hv{margin-left:auto;font-family:var(--font-mono);font-variant-numeric:tabular-nums;font-weight:500}
  .tag{font-size:var(--fs-meta);border:1px solid var(--line);border-radius:var(--r-sm);padding:0 7px;color:var(--muted)}
  .hf{color:var(--fg);padding-left:18px;overflow-wrap:anywhere}
  .hf.mono{font-family:var(--font-mono);font-size:var(--fs-label)}
  .hx{color:var(--muted);font-size:var(--fs-label);padding-left:18px}
  .sum{border-top:2px solid var(--line) !important}
  .cmp{margin:6px 0 2px;font-size:var(--fs-label);color:var(--muted)}
  .cmp.warn{color:var(--warn)}
</style>
