/*
 * 每一層的類型（摘要上的「Block 類型」條）。
 * 預設從 spec 推：s.layerTypes（attention 種類）、s.ffnTypes（dense / MoE）、s.moe；
 * 架構檔可以提供 layers(s) 覆寫，回傳同樣格式：
 *   [{ label, cells: [key, ...], legend: {key: {name, color, find?}}, marks?: {層號: 說明} }, ...]
 *   color 是 app.css 的顏色 token 名稱（attn、attn-2、attn-3、mlp、mlp-2…；同一列的變體用同色相的深淺 + 格子高度區分，見 app.css 和 Cells.svelte），find 是「在圖上看」用的 label 正規表示式
 */
import { archOf } from "./model.js";

const ATTN = s => ({
  full_attention: { name: "Global Attention", color: "attn", find: /^Decoder Layer（global）|^Decoder Layer$|^Attention Layer$/ },
  sliding_attention: { name: `Sliding window${s.sliding ? ` ${s.sliding}` : ""}`, color: "attn-2", find: /^Decoder Layer（local）|^Local Attention Layer$|^Hybrid Sparse Attention$/ },
  compressed_4: { name: "4:1 壓縮 + top-k 索引", color: "attn-2", find: /^Hybrid Sparse Attention$/ },
  compressed_2: { name: "2:1 壓縮 + 共用稀疏索引", color: "attn-2", find: /^Hybrid Sparse Attention$/ },
  compressed_1: { name: "1:1 KV + 共用稀疏索引", color: "attn", find: /^Hybrid Sparse Attention$/ },
  compressed_128: { name: "128:1 壓縮", color: "attn-3", find: /^KV Compressor$/ },
  linear_attention: s.delta ? { name: "Kimi Delta Attention", color: "attn-3", find: /^KDA Decoder Layer$/ }
    : { name: "Gated DeltaNet（線性）", color: "attn-3", find: /^GDN Layer$/ },
  deepseek_sparse_attention: { name: "Sparse MLA", color: "attn", find: /^Sparse MLA Decoder Layer$/ },
  mla_attention: { name: "MLA", color: "attn", find: /^MLA Decoder Layer$/ },
  csa_attention: { name: "CSA（壓縮索引 + MLA）", color: "attn", find: /^CSA Decoder Layer$/ },
  cross_attention: { name: "視覺交叉注意力", color: "attn-3", find: /^Cross-Attention Decoder Layer$/ },
  lightning_attention: { name: "Lightning Attention", color: "attn-3", find: /^Lightning Decoder Layer$/ },
  minimax_sparse_attention: { name: "區塊稀疏注意力", color: "attn-3", find: /^Sparse Decoder Layer$/ },
  indexed_attention: { name: s.qsa ? "Qwen Sparse Attention" : "Gated Attention", color: "attn", find: /^QSA Layer$|^Attention Layer$/ },
  modal_attention: { name: "雙向 attention（各模態分開的權重）", color: "attn-2", find: /^Modality Layer$/ },
  joint_attention: { name: "雙向 attention（共用權重）", color: "attn", find: /^Shared Layer$/ },
  conv: { name: "Short Convolution", color: "attn-3", find: /^Convolution Layer$/ },
  chunked_attention: { name: `Chunked attention ${s.chunk}`, color: "attn-2", find: /^Decoder Layer（local）/ },
  no_rope: { name: "Global Attention（NoPE）", color: "attn", find: /^Decoder Layer（global）/ },
  delta_product: { name: "Gated DeltaProduct", color: "attn-3", find: /^DeltaProduct Layer$/ },
  sparse_attention: { name: "稀疏注意力（NoPE）", color: "attn", find: /^Sparse Attention Layer$/ },
  M: { name: "Mamba-2", color: "attn-3", find: /^Mamba-2$/ },
  E: { name: "MoE", color: "mlp", find: /^MoE$|^MoE Layer$/ },
  "*": { name: "Global Attention", color: "attn", find: /^Self-Attention$/ },
  "-": { name: "Dense FFN", color: "mlp-2", find: /^MLP$/ },
});
const UNIFORM = {
  gpt2: { name: "Causal attention", find: /^Transformer Block$/ },
  bert: { name: "雙向 attention", find: /^Encoder Layer$/ },
};

export function layerRows(s) {
  if (!s) return [];
  const A = archOf(s);
  if (A.layers) return A.layers(s);
  const rows = [], L = s.L;
  // 序列混合（attention 種類）
  const at = ATTN(s), types = s.layerTypes || Array(L).fill(null);
  const legendA = {};
  const cellsA = types.map(t => {
    const k = t || "uniform";
    if (!legendA[k]) legendA[k] = t && at[t] ? at[t] : t && s.dsa?.inputNorm != null && t.includes("/")
      ? { name: `Sparse MLA${t.startsWith("shared/") ? " · 共用索引" : ""}${t.endsWith("/shared-kv") ? " · 共用 KV" : ""}${t.includes("/no-rope/") ? " · NoPE" : ""}`,
        color: "attn", find: /^Sparse Attention Indexer$|^Multi-head Latent Attention$/ }
      : t ? { name: t, color: "attn" }
      : { name: (UNIFORM[s.family]?.name) || (s.sliding ? `Sliding window ${s.sliding}` : "Attention"), color: s.sliding ? "attn-2" : "attn",
          find: UNIFORM[s.family]?.find || /^Decoder Layer$/ };
    return k;
  });
  const marks = {};
  for (const i of s.ple || []) marks[i - 1] = "N-gram Embedding";
  for (const i of s.engramLayers || []) marks[i] = "Engram";
  const ds = s.vis?.deepstack?.length || 0;
  for (let i = 0; i < ds; i++) marks[i] = (marks[i] ? marks[i] + "、" : "") + "加入 DeepStack 視覺特徵";
  rows.push({ label: "Sequence mixing", cells: cellsA, legend: legendA, marks });
  // FFN（dense / MoE）
  if (s.moe || s.ffnTypes) {
    const f = s.ffnTypes || Array(L).fill("moe");
    const legendF = {
      moe: { name: `MoE（${s.moe.E} 選 ${s.moe.k}${s.moe.sharedI ? " + shared" : ""}）`, color: "mlp", find: /^(?:Latent )?MoE$/ },
      dense: { name: `Dense FFN（${s.I}）`, color: "mlp-2", find: /^MLP$/ },
    };
    if (f.every(Boolean)) rows.push({ label: "FFN", cells: f, legend: Object.fromEntries(Object.entries(legendF).filter(([k]) => f.includes(k))) });
  }
  // 視覺編碼器
  const v = s.vis;
  if (v?.depth) {
    const full = new Set(v.fullatt || []);
    const cells = Array.from({ length: v.depth }, (_, i) => v.window && !full.has(i) ? "window" : "full");
    rows.push({ label: "視覺編碼器", vision: true, cells, legend: Object.fromEntries(Object.entries({
      window: { name: `Window attention（${v.window}${v.kind === "custom" ? "" : "px"}）`, color: "attn-2", find: /^Vision Block$|^Vision Layer$/ },
      full: { name: v.window ? "Global Attention" : "雙向 attention", color: "attn", find: /^Vision Block$|^Encoder Layer$|^(?:Pixtral Encoder|Vision) Layer$/ },
    }).filter(([k]) => cells.includes(k))) });
  }
  return rows;
}
