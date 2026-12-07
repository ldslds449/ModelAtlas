<!-- 「權重」分頁：邏輯權重（量化的 qweight / scales… 合併回原本的權重），可切換看實際存的 tensor -->
<script>
  import { app, setTensorFold } from "../lib/app.svelte.js";
  import { fmtBytes } from "../lib/format.js";
  import { buildTree, childEntries } from "../lib/tensors.js";
  import { bytesOfTensor } from "../lib/quant.js";
  import TensorTree from "./TensorTree.svelte";
  import TensorRow from "./TensorRow.svelte";
  import Toggle from "./Toggle.svelte";

  const real = $derived(app.header);
  const q = $derived(app.quant);
  let stored = $state(false);
  const canStored = $derived(!!(real && app.tensors.some(t => t.stored?.length > 1 || t.quant)));
  // 實際存的 tensor：GGUF 拆開的 experts 共用同一個原始 tensor，只列一次
  const list = $derived.by(() => {
    if (!(stored && canStored)) return app.tensors;
    const seen = new Set();
    return app.tensors.flatMap(t => (t.stored || [t]).filter(s => !seen.has(s) && seen.add(s)).map(s => ({ ...s, bytes: bytesOfTensor(s), inferred: false, storedOf: t.name })));
  });
  const tree = $derived(buildTree(list));
  const total = $derived(list.reduce((a, t) => a + (t.bytes || 0), 0));
  const dtype = $derived(app.inferredDtype);
  const roots = $derived(childEntries(tree, app.tensorFold));
</script>

<div class="tensors">
  {#if !list.length}
    <p class="note">沒有 tensor 資料。</p>
  {:else}
    <div class="bar">
      <p class="src">
        {#if real}
          <span>實際 {real.gguf ? "GGUF" : "safetensors"}</span><span>{real.shards} 個檔案</span><span>{real.tensors.length.toLocaleString()} 個 tensor</span><span>{fmtBytes(real.bytes)}</span>
          {#if q?.method === "gguf" && !stored}<span title="llama.cpp 的名稱已換成 Transformers 的命名，合併存的 experts 依模板拆開，shape 是 PyTorch 的順序；大小含 block 裡的 scale。hover 一列可以看原本的 GGUF tensor">{q.label}，平均 {q.bpw.toFixed(2)} bits，名稱已換成 Transformers 的命名</span>
          {:else if q?.method === "gguf"}<span>GGUF 原本的 tensor 名稱</span>
          {:else if q && !stored}<span title="qweight / scale 等已合併回原本的權重，shape 是還原後的維度，大小含 scale">{q.label}，已合併回原本的權重</span>{/if}
        {:else}
          <span title="名稱沿用 checkpoint 常見命名，實際檔案可能不同">由 config 推算</span><span>{list.length.toLocaleString()} 個權重</span><span>{fmtBytes(total)}</span>
          <span>{dtype || q ? "* dtype 依 config 推算" : "dtype 未知"}{q ? `，Linear 以 ${q.label} 計算` : ""}</span>
        {/if}
      </p>
      <div class="tgs">
        {#if canStored}<Toggle checked={stored} onchange={v => (stored = v)} label="顯示實際存的 tensor" />{/if}
        <Toggle checked={app.tensorFold} onchange={setTensorFold} label="合併結構相同的層" />
      </div>
    </div>
    <div class="scroll">
      <div class="tt">
        <div class="r hd"><span>名稱</span><span>Shape</span><span>dtype</span><span style="text-align:right">大小</span></div>
        {#each roots as k (k.kind + k.key + (k.from ?? ""))}
          {#if k.kind === "node"}<TensorTree node={k.node} name={k.key} fold={app.tensorFold} />{/if}
        {/each}
        {#each tree.tensors as t}<TensorRow t={t} />{/each}
      </div>
    </div>
  {/if}
</div>

<style>
  .tensors{background:var(--panel);border:1px solid var(--line);border-radius:var(--r-lg);padding:16px 20px;display:flex;flex-direction:column;gap:12px}
  .bar{display:flex;flex-wrap:wrap;gap:8px 20px;align-items:center;justify-content:space-between}
  .tgs{display:flex;flex-wrap:wrap;gap:6px 16px}
  .src{font-size:var(--fs-label);color:var(--muted);margin:0;flex:1 1 380px;display:flex;flex-wrap:wrap;gap:2px 0}
  .src span+span::before{content:"·";margin-inline:8px;color:var(--edge)}
  .scroll{overflow-x:auto}
  .tt{font-family:var(--font-mono);font-size:var(--fs-label);min-width:640px}
  .tt :global(.r){display:grid;grid-template-columns:minmax(280px,1fr) 190px 76px 80px;gap:10px;padding:1px 0;align-items:baseline}
  .tt :global(.r .s){color:var(--text)}
  .tt :global(.r .d){color:var(--muted);font-size:var(--fs-meta)}
  .tt :global(.r .p){text-align:right;font-variant-numeric:tabular-nums;color:var(--muted);font-size:var(--fs-label)}
  /* 窄螢幕：每個權重兩行，第一行名稱和大小，第二行 shape 和 dtype，不用左右捲 */
  @media (max-width:560px){
    .tensors{padding:12px 14px}
    .tt{min-width:0}
    .tt :global(.r){grid-template-columns:minmax(0,1fr) auto;gap:0 12px}
    .tt :global(.r .n){overflow-wrap:anywhere}
    .tt :global(.r .s){grid-column:1;color:var(--muted);font-size:var(--fs-label);padding-left:1.1em}
    .tt :global(.r .d){grid-column:2;grid-row:2;text-align:right}
    .tt :global(.r .p){grid-column:2;grid-row:1}
    .tt :global(.r .s:empty),.tt :global(.r .d:empty),.hd span:nth-child(2),.hd span:nth-child(3){display:none}
    .tt :global(.leaf){padding:2px 0 4px}
    .tt :global(.kids){padding-left:10px}
  }
  .hd{font-family:var(--font-body);font-size:var(--fs-label);color:var(--muted);border-bottom:1px solid var(--line);padding-bottom:4px;margin-bottom:4px}
</style>
