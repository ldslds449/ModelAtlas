<!-- 「權重 Tensors」分頁：邏輯權重（量化的 qweight / scales… 合併回原本的權重），可切換看實際存的 tensor -->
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
  const list = $derived(stored && canStored ? app.tensors.flatMap(t => (t.stored || [t]).map(s => ({ ...s, bytes: bytesOfTensor(s), inferred: false, storedOf: t.name }))) : app.tensors);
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
          來源：實際的 safetensors header（{real.shards} 個檔案、{real.tensors.length.toLocaleString()} 個 tensor、約 {fmtBytes(real.bytes)}）。
          {#if q && !stored}量化的權重（{q.label}）已把 qweight / scale 等合併回原本的權重，shape 是還原後的維度，大小含 scale。{/if}
        {:else}
          來源：由 config 和模板推算（{list.length.toLocaleString()} 個權重，約 {fmtBytes(total)}）。名稱沿用 checkpoint 常見命名，實際檔案可能不同；
          dtype {dtype || q ? "是依 config 推定的（標 *）" : "未知（config 沒寫）"}{q ? `；Linear 權重以 ${q.label} 計算` : ""}。
        {/if}
      </p>
      <div class="tgs">
        {#if canStored}<Toggle checked={stored} onchange={v => (stored = v)} label="顯示實際存的 tensor" />{/if}
        <Toggle checked={app.tensorFold} onchange={setTensorFold} label="合併結構相同的層" />
      </div>
    </div>
    <div class="scroll">
      <div class="tt">
        <div class="r hd"><span>名稱</span><span>Shape（維度）</span><span>dtype</span><span style="text-align:right">大小</span></div>
        {#each roots as k (k.kind + k.key + (k.from ?? ""))}
          {#if k.kind === "node"}<TensorTree node={k.node} name={k.key} fold={app.tensorFold} />{/if}
        {/each}
        {#each tree.tensors as t}<TensorRow t={t} />{/each}
      </div>
    </div>
  {/if}
</div>

<style>
  .tensors{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px;display:flex;flex-direction:column;gap:10px}
  .bar{display:flex;flex-wrap:wrap;gap:8px 20px;align-items:center;justify-content:space-between}
  .tgs{display:flex;flex-wrap:wrap;gap:6px 16px}
  .src{font-size:.8rem;color:var(--muted);margin:0;flex:1 1 380px}
  .scroll{overflow-x:auto}
  .tt{font-family:var(--font-mono);font-size:.8rem;min-width:640px}
  .tt :global(.r){display:grid;grid-template-columns:minmax(280px,1fr) 190px 76px 80px;gap:10px;padding:1px 0;align-items:baseline}
  .tt :global(.r .s){color:var(--text)}
  .tt :global(.r .d){color:var(--muted);font-size:.72rem}
  .tt :global(.r .p){text-align:right;font-variant-numeric:tabular-nums;color:var(--muted);font-size:.74rem}
  .hd{font-family:var(--font-body);font-size:.72rem;letter-spacing:.05em;color:var(--muted);text-transform:uppercase;font-weight:600;border-bottom:1px solid var(--line);padding-bottom:4px;margin-bottom:4px}
</style>
