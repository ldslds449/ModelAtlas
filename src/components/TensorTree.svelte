<!-- 權重樹的一個資料夾節點（遞迴）。子節點在展開時才產生，避免上萬個 expert tensor 一次塞進畫面。 -->
<script>
  import { fmtBytes } from "../lib/format.js";
  import { treeBytes, childEntries } from "../lib/tensors.js";
  import TensorTree from "./TensorTree.svelte";
  import TensorRow from "./TensorRow.svelte";

  let { node, name, depth = 0, fold = false } = $props();
  // 初始值：前兩層預設展開，之後由使用者控制
  // svelte-ignore state_referenced_locally
  let open = $state(depth < 2);
  const kids = $derived(open ? childEntries(node, fold) : []);
</script>

<div class="dir">
  <button type="button" class="r sum" aria-expanded={open} onclick={() => (open = !open)}>
    <span class="n"><svg class="tw" viewBox="0 0 16 16" aria-hidden="true"><path d="M6 4l4 4-4 4" /></svg>{name}</span><span class="s"></span><span class="d"></span><span class="p">{fmtBytes(treeBytes(node))}</span>
  </button>
  {#if open}
    <div class="kids">
      {#each node.tensors as t}<TensorRow {t} />{/each}
      {#each kids as k (k.kind + k.key + (k.from ?? ""))}
        {#if k.kind === "node"}<TensorTree node={k.node} name={k.key} depth={depth + 1} {fold} />
        {:else}<div class="r same"><span class="n">{k.from}{k.from !== k.to ? ` … ${k.to}` : ""}（結構與 {k.base} 相同，共 {k.count} 個）</span><span class="s"></span><span class="d"></span><span class="p">{fmtBytes(k.bytes)}</span></div>{/if}
      {/each}
    </div>
  {/if}
</div>

<style>
  .sum{all:unset;cursor:pointer;width:100%;box-sizing:border-box}
  .sum:focus-visible{outline:2px solid var(--accent)}
  .sum:hover .n{color:var(--accent)}
  .tw{width:.9em;height:.9em;margin-right:.2em;vertical-align:-.1em;fill:none;stroke:var(--muted);stroke-width:1.6;stroke-linecap:round;stroke-linejoin:round;transition:transform .12s ease-out}
  .sum[aria-expanded="true"] .tw{transform:rotate(90deg)}
  .kids{padding-left:16px;border-left:1px solid var(--line);margin-left:5px}
  .same .n{color:var(--muted);padding-left:1.1em;font-style:italic}
</style>
