import { prod, fmtEps } from "./format.js";
import { actName, archOf } from "./model.js";
/* 參數分布：依 tensor 名稱分類 */
export const PCATS = [
  ["vocab","詞表（embedding + LM head）","emb"],
  ["attn","Attention / 序列混合","attn"],
  ["ffn","FFN / MoE","mlp"],
  ["vision","視覺編碼器 + projector","rope"],
  ["other","Norm 與其他","norm"]];
export function pcat(name){
  if (/(^|\.)(visual|vision_tower|vision_model)\.|multi_modal_projector/.test(name)) return "vision";
  const parts = name.split("."), mod = parts.slice(0,-1).join(".");
  if (/(^|\.)[^.]*(norm|ln_\w*|layernorm)[^.]*$/i.test(mod)) return "other";
  if (/embed|lm_head|wte|wpe|cls\.predictions|ngram|ple_/.test(name)) return "vocab";
  if (/self_attn|\.attn\.|attention|linear_attn|indexer|deltanet/.test(name)) return "attn";
  if (/mlp|expert|ffn|intermediate|\.output\.dense|moe|router|\.gate\./.test(name)) return "ffn";
  return "other";
}
export function paramBreakdown(list){
  const by = Object.fromEntries(PCATS.map(([k])=>[k,0])); let experts = 0, total = 0, lookup = 0;
  for (const t of list){
    const n = prod(t.shape); total += n; by[pcat(t.name)] += n;
    if (/\.experts\./.test(t.name) && !/shared/.test(t.name)) experts += n;
    if (/ngram_embedding/.test(t.name)) lookup += n;  // n-gram 表：每個 token 只查幾列
  }
  return {by,total,experts,lookup};
}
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
    else rows.push(["輸入",`${v.S}×${v.S} · ${v.p}×${v.p} patch → ${v.N} 個 patch${v.clip?" + [CLS]":""}`],
      v.proj==="llava" && ["Projector",`2 層 MLP（${actName(v.projAct)}）· 用第 ${v.featLayer.join("、")} 層的輸出`],
      v.proj==="gemma3" && ["Projector",`avg pool → RMSNorm → Linear`],
      ["每張圖",`${v.proj==="gemma3"?v.mmTokens:v.select==="full"?v.N+1:v.N} 個 token`]);
    sec.push(["視覺",rows]);
  }
  return sec.map(([t,rows])=>[t,rows.filter(r=>r && r[1]!=null && r[1]!=="" && !String(r[1]).includes("undefined"))]);
}

/**
 * 摘要最上面的「維度」：[[標籤, 值, 說明?]]。架構可以提供 dims(s) 覆寫或補充（回傳同樣格式，null 的項目略過）。
 */
export function dimsOf(s){
  const A = archOf(s);
  if (A.dims) return A.dims(s).filter(Boolean);
  const k = n => n>=1024 && n%1024===0 ? `${n/1024}K` : n.toLocaleString();
  const d = [["hidden", s.H], ["層數", s.L],
    ["Attention", s.nkv && s.nkv!==s.nh ? `${s.nh} Q / ${s.nkv} KV × ${s.hd}` : `${s.nh} heads × ${s.hd}`],
    s.moe ? ["MoE", `${s.moe.E} 選 ${s.moe.k} · ${s.moe.I}`, `${s.moe.E} 個 expert，每個 token 用 ${s.moe.k} 個；expert intermediate ${s.moe.I}${s.moe.sharedI?`，shared ${s.moe.sharedI}`:""}`]
      : ["FFN", `${s.H} → ${s.I}`],
    ["vocab", s.V?.toLocaleString?.() ?? s.V], s.maxPos && ["context", k(s.maxPos)]];
  if (s.lin) d.splice(3, 0, ["DeltaNet", `${s.lin.nv} heads × ${s.lin.dv}`]);
  if (s.vis) d.push(["視覺", `${s.vis.depth} 層 × ${s.vis.D}`, s.vis.name]);
  return d.filter(r => r && r[1]!=null && !String(r[1]).includes("undefined"));
}

/**
 * MoE 的數字：list 是權重清單（邏輯權重或模板推算）。expert 參數從 tensor 名稱算（.experts.，不含 shared），
 * 所以有 header 時用的是實際權重。
 */
export function moeStats(s, list) {
  const m = s.moe;
  if (!m) return null;
  const nMoe = s.ffnTypes ? s.ffnTypes.filter(f => f === "moe").length : s.L, nDense = s.L - nMoe;
  let experts = 0, shared = 0, router = 0, total = 0, lookup = 0;
  for (const t of list) {
    const n = prod(t.shape); total += n;
    if (/(^|\.)(visual|vision_tower|vision_model)\.|multi_modal_projector|^mtp\./.test(t.name)) { total -= n; continue; }
    if (/\.experts\./.test(t.name) && !/shared/.test(t.name)) experts += n;
    else if (/shared_expert/.test(t.name)) shared += n;
    else if (/\.(gate|router)\.weight$|block_sparse_moe\.gate/.test(t.name)) router += n;
    if (/ngram_embedding/.test(t.name)) lookup += n;
  }
  const perExpert = experts / (m.E * nMoe || 1);
  const activeExperts = perExpert * m.k * nMoe;
  const active = total - experts + activeExperts - lookup;
  return { nMoe, nDense, experts, shared, router, total, perExpert, activeExperts, active, lookup };
}
