<!-- 權重表的一列（葉節點）。dtype 是推算的（沒有 header）時加 *；量化權重標 tag，hover 看實際存了哪些 tensor。 -->
<script>
  import { fmtShape, fmtBytes, fmtP, prod } from "../lib/format.js";
  let { t } = $props();
  const tip = $derived(t.gguf
    ? "GGUF 裡存成：\n" + t.stored.map(s => `${s.name}  ${fmtShape(s.shape)}  ${s.dtype}`).join("\n") + (t.split === "experts" ? "\n（這一層所有 experts 合併存成一個 tensor，這裡依模板拆開）" : t.split === "fused" ? "\n（好幾個權重合併存成一個 tensor，這裡依模板的 shape 切開）" : "")
    : t.stored?.length > 1 || (t.stored && t.quant)
    ? "實際存成：\n" + t.stored.map(s => `${s.name.split(".").pop()}  ${fmtShape(s.shape)}  ${s.dtype}`).join("\n")
    : `${fmtP(prod(t.shape))} 個參數`);
</script>

<div class="r leaf" title={tip}>
  <span class="n">{t.leaf}</span><span class="s">{fmtShape(t.shape)}</span>
  {#if t.dtype}<span class="d" class:inf={t.inferred} class:q={t.quant}>{t.dtype}{t.inferred ? "*" : ""}</span>
  {:else}<span class="d" title="沒有讀到 safetensors header，config 也沒寫 dtype">—</span>{/if}
  <span class="p">{t.bytes ? fmtBytes(t.bytes) : "—"}</span>
</div>

<style>
  .leaf .n{padding-left:1.1em}
  .inf{font-style:italic;opacity:.85}
  .q{color:var(--accent)!important;font-weight:600}
</style>
