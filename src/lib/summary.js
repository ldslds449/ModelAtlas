import { prod, fmtEps } from "./format.js";
import { actName, archOf } from "./model.js";
import { isMtp } from "./verify.js";
/* 參數分布：依 tensor 名稱分類 */
export const PCATS = [
  ["vocab","Vocab（embedding + LM head）","emb"],
  ["attn","Attention / sequence mixing","attn"],
  ["ffn","FFN / MoE","mlp"],
  ["vision","視覺編碼器 + projector","rope"],
  ["other","Norm 與其他","norm"]];
const isVision = name => /(^|\.)(visual|vision|vision_tower|vision_model|vision_encoder|vision_embedder|embed_vision|multi_modal_projector|mm_projector|patch_merger|patch_merge_mlp|vision_language_adapter|vision_adapter|vision_projection|aligner|vit|visual_model|visual_bridge_model|image_tower|sam_model|mlp_AR|connector|layerwise_projectors|spatial_projectors|vit_large_projector|vit_merger)\.|^pre_mm_projector_norm\.|^linear_proj\.|^(?:vpm|resampler)\.|^model\.(?:projector|merger|subpatch_\w+|build_subpatch_embeddings)\.|(?:^|\.)image_(start|end|newline)$|\.view_seperator$/.test(name);
const isExpert = name => /\.experts\.|\.expert_mlp\.|\.moe_mlp\.W_|^model\.layers\.\d+\.moe\.(gate_proj|up_proj|down_proj)\.weight$|^layers\.\d+\.feed_forward\.(up_proj|down_proj|expert_output_norm\.scale)$/.test(name) && !/shared/.test(name);
const isLookup = name => /ngram_embedding|(?:^|\.)oe_embed_tokens\d+\.|\.engram\.embed\.weight$|\.engram\.table$|\.engram_layer\.multi_head_embedding\./.test(name);
export function pcat(name){
  if (isVision(name)) return "vision";
  const parts = name.split("."), mod = parts.slice(0,-1).join(".");
  if (/(^|\.)[^.]*(norm|ln_\w*|layernorm)[^.]*$/i.test(mod)) return "other";
  if (/embed|lm_head|wte|wpe|cls\.predictions|ngram|ple_|^output_proj$|^(shared|output|head)\.weight$/.test(name)) return "vocab";
  if (/self_attn|\.attn\.|attention|Attention|linear_attn|indexer|deltanet/.test(name)) return "attn";
  if (/mlp|expert|ffn|feed_forward|DenseReluDense|intermediate|\.output\.dense|moe|router|\.gate\./.test(name)) return "ffn";
  return "other";
}
export function paramBreakdown(list){
  const by = Object.fromEntries(PCATS.map(([k])=>[k,0])); let experts = 0, total = 0, lookup = 0;
  for (const t of list){
    const n = prod(t.shape); total += n; by[pcat(t.name)] += n;
    if (isExpert(t.name)) experts += n;
    if (isLookup(t.name)) lookup += n;
  }
  return {by,total,experts,lookup};
}
const EN_LABEL = {
  架構: "Architecture", 視覺: "Vision", 序列混合: "Sequence mixing", 其他: "Other",
  模型類別: "Model class", 層數: "Layers", 最長位置: "Max position", "共用 embedding": "Tied embedding",
  類型: "Type", 位置編碼: "Position encoding", 結構: "Structure", 激活: "Activation", "expert 大小": "Expert size",
  編碼器: "Encoder", 輸入: "Input", 輸出: "Output", "輸出 gate": "Output gate", 位置: "Placement", 縮放: "Scale", 每張圖: "Per image",
  // 英文標籤統一句首大寫；model_type、head_dim 是 config 的欄位名稱，保持原樣
  hidden: "Hidden", vocab: "Vocab", heads: "Heads", intermediate: "Intermediate", "dense intermediate": "Dense intermediate",
  "shared expert": "Shared expert", "sliding window": "Sliding window", residual: "Residual", "soft-cap": "Soft-cap", "logit soft-cap": "Logit soft-cap",
};
export function detailSections(s){
  const yes = b => b ? "是" : "否", sec = [];
  const attnKind = (nh,nkv) => nkv===nh ? "MHA" : nkv===1 ? "MQA" : `GQA（每 ${nh/nkv} 個 Q 共用 1 組 KV）`;
  const ffn = s.moe ? [["結構",`MoE · ${s.moe.E} 個 expert，每個 token 用 ${s.moe.k} 個`],["expert 大小",`${s.H} → ${s.moe.I} → ${s.H}`],
      s.moe.sharedI && ["shared expert",`${s.moe.sharedI}${s.moe.sharedGate?"（有 gate）":""}`], s.I && s.family!=="qwen4" && s.moe.I!==s.I && ["dense intermediate",s.I]]
    : [["結構", s.family==="gpt2"||s.family==="bert" ? "兩層 Linear" : /gelu/i.test(s.act)?"GeGLU（gate × up）":"SwiGLU（gate × up）"],["intermediate",`${s.H} → ${s.I} → ${s.H}`]];
  const A = archOf(s);
  if (A.sections){ sec.push(...A.sections(s,{yes,attnKind,ffn})); } else {
    const dec = !["gpt2", "bert"].includes(s.family);
    const attn = s.mla ? "MLA" : s.family === "deepseek4" ? "Hybrid Sparse Attention" : attnKind(s.nh,s.nkv);
    const position = s.family === "nemotron" ? "NoPE" : dec
      ? (s.mrope ? `M-RoPE · θ = ${s.ropeTheta} · ${s.mrope.section.join("/")}` : `RoPE · θ = ${s.ropeTheta}${s.ropeType ? ` · ${s.ropeType}` : ""}`)
      : "learned absolute";
    sec.push(["架構",[["模型類別",s.arch],["model_type",s.cfgType],["層數",s.L],["hidden",s.H],["vocab",s.V],s.maxPos && ["最長位置",s.maxPos],
      dec && ["共用 embedding",yes(s.tie)], s.family==="bert" && ["輸出",s.mlmHead?"MLM head":"pooler"]]]);
    sec.push(["Attention",[["類型",attn],["heads",s.mla ? `${s.nh} Q` : `${s.nh} Q / ${s.nkv} KV`],["head_dim",s.mla ? s.mla.nope + s.mla.rotary : s.hd],
      s.mla && ["KV latent",s.mla.kvRank],
      s.qkNorm && ["QK-Norm","有（q_norm / k_norm）"], s.sliding && ["sliding window",`${s.sliding}${s.slidingPattern?`（每 ${s.slidingPattern} 層 1 層全域）`:""}`],
      s.attnScale && ["縮放",`× ${s.attnScale}^-0.5`], s.attnSoftcap && ["soft-cap",s.attnSoftcap],
      ["位置編碼", position]]]);
    sec.push(["FFN",[...ffn,["激活",actName(s.act)]]]);
    sec.push(["Norm",[["類型",s.norm==="rms"?(s.gemma || s.centeredNorm?"RMSNorm（× (1 + w)）":"RMSNorm"):"LayerNorm"],["ε",fmtEps(s.eps)],
      s.sandwich && ["位置","sandwich（attention / FFN 前後都有）"], s.family==="bert" && ["位置","post-LN"],
      s.finalSoftcap && ["logit soft-cap",s.finalSoftcap]]]);
  }
  const v = s.vis;
  if (v){
    const rows = [["編碼器",v.name],["層數",v.depth],["hidden",`${v.D} · ${v.nh} heads × ${v.hd}`],["MLP",`${v.D} → ${v.I} → ${v.D} · ${actName(v.act)}${v.variant==="v25"?"（SwiGLU）":""}`]];
    if (v.kind==="qwen") rows.push(["輸入",`動態解析度 · ${v.p}×${v.p} patch · 每 ${v.tp} 幀一組`],
      ["輸出",`每 ${v.ms}×${v.ms} patch 合併成 1 個 token → ${v.out} 維`], v.window && ["Attention",`window ${v.window} px，第 ${v.fullatt.join("、")} 層全域`],
      v.deepstack.length && ["DeepStack",`第 ${v.deepstack.join("、")} 層的特徵加到語言模型前 ${v.deepstack.length} 層`]);
    else if (v.kind === "custom") {
      rows.push(["hidden", v.H], v.patch && v.depth && ["Patch 邊長", v.patch],
        v.globalDepth && ["全域視覺層", v.globalDepth]);
    } else rows.push(["輸入",`${v.S}×${v.S} · ${v.p}×${v.p} patch → ${v.N} 個 patch${v.clip?" + [CLS]":""}`],
      v.proj==="llava" && ["Projector",`2 層 MLP（${actName(v.projAct)}）· 用第 ${v.featLayer.join("、")} 層的輸出`],
      v.proj==="gemma3" && ["Projector",`avg pool → RMSNorm → Linear`],
      ["每張圖",`${v.proj==="gemma3"?v.mmTokens:v.select==="full"?v.N+1:v.N} 個 token`]);
    sec.push(["視覺",rows]);
  }
  // 標題和欄位名稱一律用英文（值保留中文說明）；架構檔的 sections() 也走這裡
  const en = k => EN_LABEL[k] ?? k;
  return sec.map(([t,rows])=>[en(t),rows.filter(r=>r && r[1]!=null && r[1]!=="" && !String(r[1]).includes("undefined")).map(([k,...v])=>[en(k),...v])]);
}

/**
 * 摘要最上面的「維度」：[[標籤, 值, 說明?]]。架構可以提供 dims(s) 覆寫或補充（回傳同樣格式，null 的項目略過）。
 */
export function dimsOf(s){
  const A = archOf(s);
  if (A.dims) return A.dims(s).filter(Boolean);
  const k = n => n>=1024 && n%1024===0 ? `${n/1024}K` : n.toLocaleString();
  const d = [["hidden", s.H], ["Layers", s.L],
    s.nkv && s.nkv!==s.nh ? ["Attention", `${s.nh} Q / ${s.nkv} KV × ${s.hd}`, `${s.nh} 個 query head、${s.nkv} 組 key/value head，每個 head ${s.hd} 維`]
      : ["Attention", `${s.nh} heads × ${s.hd}`, `${s.nh} 個 head，每個 head ${s.hd} 維`],
    s.moe ? ["MoE", `${s.moe.E} 選 ${s.moe.k} · ${s.moe.I}`, `${s.moe.E} 個 expert，每個 token 用 ${s.moe.k} 個；expert intermediate ${s.moe.I}${s.moe.sharedI?`，shared ${s.moe.sharedI}`:""}`]
      : ["FFN", `${s.H} → ${s.I}`, `hidden ${s.H} 放大到 intermediate ${s.I} 再投影回來`],
    ["vocab", s.V?.toLocaleString?.() ?? s.V], s.maxPos && ["context", k(s.maxPos)]];
  if (s.lin) d.splice(3, 0, ["DeltaNet", `${s.lin.nv} heads × ${s.lin.dv}`]);
  if (s.vis) d.push(["視覺", s.vis.depth ? `${s.vis.depth} 層 × ${s.vis.D ?? s.vis.H}` : s.vis.name, s.vis.name]);
  const au = s.vis?.audio ?? s.audio;
  if (au?.d_model) d.push(["聲音", `${au.encoder_layers} 層 × ${au.d_model}`, "聲音編碼器"]);
  return d.filter(r => r && r[1]!=null && !String(r[1]).includes("undefined"));
}

/**
 * MoE 的數字：list 是權重清單（邏輯權重或模板推算）。expert 參數從 tensor 名稱算（.experts.，不含 shared），
 * 所以有 header 時用的是實際權重。
 */
/**
 * 不算進主模型的權重：視覺編碼器（純文字模型才排除）和 MTP。
 * MTP 有兩種存法：mtp.*，或像 DeepSeek-V3 那樣接在語言模型最後一層後面（model.layers.{num_hidden_layers}.*）。
 */
/** checkpoint 裡有、但模型用不到的權重（例如 Clef-Omni 留著 Qwen3-Omni 的 talker、code2wav） */
export const isUnusedTensor = (name, s) => !!s?.unused?.some(p => p instanceof RegExp ? p.test(name) : name.startsWith(p));
export function isExtraTensor(name, s, { vision = !s?.vis } = {}) {
  if (isMtp(name) || /^model\.dfly_layers\./.test(name) || isUnusedTensor(name, s)) return true;   // MTP、HY4 的 DFly2 草稿器、不使用的權重
  if (isVision(name)) return vision;
  const m = !/visual|vision/.test(name) && /(?:^|\.)(?:model|language_model)\.layers\.(\d+)\./.exec(name);
  return !!(m && s?.L && +m[1] >= s.L);
}
export function moeStats(s, list) {
  const m = s.moe;
  if (!m) return null;
  const nMoe = s.ffnTypes ? s.ffnTypes.filter(f => f === "moe").length : s.L, nDense = s.L - nMoe;
  let experts = 0, shared = 0, router = 0, total = 0, lookup = 0, idle = 0;
  const share = archOf(s).share;
  for (const t of list) {
    const n = prod(t.shape); total += n;
    if (isExtraTensor(t.name, s, { vision: true }) || /^(speech_embeddings|apm|audio_projection_layer|tts)\.|(^|\.)audio_(tower|encoder)\./.test(t.name)) { total -= n; continue; }
    if (share) idle += n * (1 - share(s, t.name));   // 每種模態各一份的權重，一個 token 只用一份
    if (isExpert(t.name)) experts += n;
    else if (/share[d]?_expert|^layers\.\d+\.shared\.\d+\.|\.shared_(?:gate_up|down)_proj/.test(t.name)) shared += n;
    else if (/\.(gate|router)\.weight$|block_sparse_moe\.gate|\.mlp\.router$|\.gate_kernel$/.test(t.name)) router += n;
    if (isLookup(t.name)) lookup += n;
  }
  const perExpert = experts / (m.E * nMoe || 1);
  const activeExperts = perExpert * m.k * nMoe;
  const active = total - experts + activeExperts - lookup - idle;
  return { nMoe, nDense, experts, shared, router, total, perExpert, activeExperts, active, lookup };
}
