/*
 * 可重複使用的積木：Linear、Norm、RoPE、Attention、MLP、MoE、Embedding、LM Head、層的堆疊。
 * 架構檔（src/archs/*.js）用這些積木組出整張圖；新的架構如果只是參數不同，通常不需要新增積木。
 *
 * 大多數積木的第一個參數 s 是 spec（由架構的 spec() 產生），用到的欄位：
 *   H hidden、nh / nkv / hd attention heads、I intermediate、act 激活、norm "rms"|"layer"、eps、gemma（× (1 + w)）、
 *   qkNorm、ropeTheta / ropeType / mrope、sliding、attnScale、attnSoftcap、fused、mlpBias、moe
 */
import { op, grp, res, par } from "./ir.js";
import { fmtEps } from "../format.js";

export const ACT = {quick_gelu:"QuickGELU",silu:"SiLU",swish:"SiLU",gelu:"GELU",gelu_new:"GELU (tanh)",gelu_pytorch_tanh:"GELU (tanh)",gelu_fast:"GELU (fast)",relu:"ReLU",relu2:"ReLU²"};
export const actName = a => ACT[a] || a;
export function lin(label, path, inD, outD, inShape, bias, conv1d){
  const w = [[path+".weight", conv1d ? [inD,outD] : [outD,inD]]];
  if (bias) w.push([path+".bias",[outD]]);
  return op(label,{kind:"mm",sub:`Linear ${inD} → ${outD}${bias?" + bias":""}`,shape:[...inShape.slice(0,-1),outD],w});
}
export function normGrp(s,label,path,shape,opt={}){
  const H = shape[shape.length-1], red=[...shape.slice(0,-1),1];
  if (s.norm==="rms"){
    const plus1 = s.gemma;
    return grp(label||"RMSNorm",{kind:"norm",shape,sub:`ε = ${fmtEps(s.eps)}`},[
      op("x²",{kind:"ew",shape}),
      op("mean (最後一維)",{kind:"ew",shape:red}),
      op("+ ε → rsqrt",{kind:"ew",shape:red,sub:"1 / √(mean + ε)"}),
      op("x × rsqrt",{kind:"ew",shape}),
      op(plus1?"× (1 + weight)":"× weight",{kind:"ew",shape,w:[[path+".weight",[H]]]})]);
  }
  return grp(label||"LayerNorm",{kind:"norm",shape,sub:`ε = ${fmtEps(s.eps)}`},[
    op("mean → x − μ",{kind:"ew",shape}),
    op("variance",{kind:"ew",shape:red}),
    op("÷ √(var + ε)",{kind:"ew",shape}),
    op("× γ + β",{kind:"ew",shape,w:[[path+(opt.ln?".gamma":".weight"),[H]],[path+(opt.ln?".beta":".bias"),[H]]]})]);
}
export function ropeGrp(s,shape){
  const sub = s.ropeSub || (s.mrope ? `M-RoPE · θ = ${s.ropeTheta} · 時間/高/寬 = ${s.mrope.section.join("/")}${s.mrope.interleaved?"（交錯）":""}`
    : `θ = ${s.ropeTheta}${s.ropeType?` · ${s.ropeType} scaling`:""}`);
  return grp("RoPE",{kind:"rope",shape,sub},[
    par([{label:"COS",c:[op("x × cos",{kind:"ew",shape})]},
         {label:"SIN",c:[op("rotate_half(x)",{kind:"sh",shape,sub:"[x₁, x₂] → [−x₂, x₁]"}),op("× sin",{kind:"ew",shape})]}]),
    op("相加",{kind:"ew",shape})]);
}
export function headSplit(n,hd,shape0){ const [B,T]=shape0; return op("reshape + transpose",{kind:"sh",shape:[B,n,T,hd],sub:`${n*hd} → ${n} heads × ${hd}`}); }

/* attention：o = {P, names:{q,k,v,o}, rope, causal, bias:{qkv,o}, conv1d, fused:"c_attn"|"qkv_proj", oPath（o_proj 不在 P 底下時）, title, mask:[label, sub]} */
export function attnGrp(s,x,o){
  const [B,T,H]=x, {nh,nkv,hd}=s, qD=nh*hd, kD=nkv*hd, P=o.P, h4=[B,nh,T,hd], k4=[B,nkv,T,hd];
  const rep = nkv<nh ? nh/nkv : 1;
  const branch = (lab,n,d,name,isQ,isV) => {
    const sh=[B,n,T,hd], steps=[];
    if (!o.fused) steps.push(lin(`${name}`,P+"."+name,H,d,x,o.bias.qkv,o.conv1d));
    steps.push(headSplit(n,hd,x));
    if (!isV && s.qkNorm) steps.push(normGrp(s,`${isQ?"q":"k"}_norm (RMSNorm)`,P+(isQ?".q_norm":".k_norm"),sh));
    if (!isV && o.rope) steps.push(ropeGrp(s,sh));
    if (!isQ && rep>1) steps.push(op("repeat_kv",{kind:"sh",shape:h4,sub:`每個 KV head 複製 ${rep} 份`}));
    return {label:lab,c:steps};
  };
  const scale = s.attnScale ? `× ${s.attnScale}^-0.5` : `÷ √${hd}`;
  const steps = [
    o.fused && lin(`${o.fused} (QKV 合併)`,P+"."+o.fused,H,qD+2*kD,x,o.bias.qkv,o.conv1d),
    o.fused && op("split → Q, K, V",{kind:"sh",sub:`${qD} / ${kD} / ${kD}`,shape:[B,T,qD]}),
    par([branch("Q",nh,qD,o.names.q,true,false),branch("K",nkv,kD,o.names.k,false,false),branch("V",nkv,kD,o.names.v,false,true)]),
    op("Q · Kᵀ",{kind:"mm",shape:[B,nh,T,T],sub:"attention scores"}),
    op(scale,{kind:"ew",shape:[B,nh,T,T]}),
    s.attnSoftcap && op("soft-cap",{kind:"ew",shape:[B,nh,T,T],sub:`${s.attnSoftcap} · tanh(x / ${s.attnSoftcap})`}),
    o.mask ? op(o.mask[0],{kind:"ew",shape:[B,nh,T,T],sub:o.mask[1]})
    : op(o.causal?"+ causal mask":"+ padding mask",{kind:"ew",shape:[B,nh,T,T],sub:o.causal?(s.sliding?`sliding window ${s.sliding}${s.slidingPattern?`（每 ${s.slidingPattern} 層有 1 層看全部）`:""}`:"只看自己和之前的 token"):"雙向，遮掉 padding"}),
    op("softmax",{kind:"sm",shape:[B,nh,T,T]}),
    op("· V",{kind:"mm",shape:h4}),
    op("transpose + reshape",{kind:"sh",shape:[B,T,qD],sub:`${nh} heads 合併`}),
    lin(o.oLabel||o.names.o,o.oPath||P+"."+o.names.o,qD,H,[B,T,qD],o.bias.o,o.conv1d)
  ];
  const kind = nkv===nh ? `MHA · ${nh} heads` : nkv===1 ? `MQA · ${nh} Q heads` : `GQA · ${nh} Q / ${nkv} KV heads`;
  return grp(o.title||"Self-Attention",{kind:"attn",shape:x,sub:`${kind} · head_dim ${hd}`},steps);
}
export function gatedMlp(s,x,P,I,names,title,o={}){
  const [B,T,H]=x, a=actName(s.act), I3=[B,T,I], nm = names||{gate:"gate_proj",up:"up_proj",down:"down_proj"};
  const glu = /gelu/i.test(s.act) ? "GeGLU" : "SwiGLU";
  const pre = s.fused && !o.noFuse ? [lin("gate_up_proj (合併)",P+".gate_up_proj",H,2*I,x,s.mlpBias), op("split → gate, up",{kind:"sh",shape:I3})] : [];
  const gb = s.fused && !o.noFuse ? [op(a,{kind:"ew",shape:I3})] : [lin(nm.gate,P+"."+nm.gate,H,I,x,s.mlpBias),op(a,{kind:"ew",shape:I3})];
  const ub = s.fused && !o.noFuse ? [op("(up)",{kind:"sh",shape:I3})] : [lin(nm.up,P+"."+nm.up,H,I,x,s.mlpBias)];
  return grp(title||"MLP",{kind:"mlp",shape:x,sub:`${glu} · ${H} → ${I} → ${H}`,repeat:o.repeat,rvar:o.rvar},[
    pre, par([{label:"GATE",c:gb},{label:"UP",c:ub}]),
    op("gate ⊙ up",{kind:"ew",shape:I3,sub:"逐元素相乘"}),
    lin(nm.down,P+"."+nm.down,I,H,I3,s.mlpBias)]);
}
export function moeGrp(s,x,P){
  const [B,T,H]=x, m=s.moe, nm = m.mixtral ? {gate:"w1",up:"w3",down:"w2"} : null;
  const base = m.mixtral ? P.replace(/\.mlp$/,".block_sparse_moe") : P;
  return grp("MoE",{kind:"mlp",shape:x,sub:`${m.E} experts · 每個 token 用 top-${m.k}`},[
    lin("router",base+".gate",H,m.E,x,false),
    op(`${m.router==="sigmoid"?"sigmoid":"softmax"} → top-k`,{kind:"sm",shape:[B,T,m.k],
      sub:`${m.nGroup?`先選 ${m.topkGroup} 組（共 ${m.nGroup} 組），`:""}選出 ${m.k} 個 expert 和權重${m.normTopk?"，再正規化成總和 1":""}`}),
    par([
      {label:"ROUTED",c:[gatedMlp(s,x,base+".experts.{e}",m.I,nm,"Expert",{repeat:m.E,rvar:"e",noFuse:true})]},
      m.sharedI && {label:"SHARED",c:[gatedMlp(s,x,base+".shared_expert",m.sharedI,null,"Shared Expert",{noFuse:true}),
        m.sharedGate && lin("shared_expert_gate",base+".shared_expert_gate",H,1,x,false)]}
    ].filter(Boolean)),
    op("加權相加",{kind:"ew",shape:x,sub:`top-${m.k} 輸出 × router 權重${m.sharedI?" + shared":""}`})]);
}

/** 兩層的 FFN：up → act → down（GPT-2、BERT、ViT 用） */
export function mlp2(s, x, { up, down, P, I, bias = true, conv1d = false, title = "MLP", kind = "mlp" }) {
  const I3 = [...x.slice(0, -1), I], H = x[x.length - 1];
  return grp(title, { kind, shape: x, sub: `${H} → ${I} → ${H} · ${actName(s.act)}` }, [
    lin(up, P + "." + up, H, I, x, bias, conv1d), op(actName(s.act), { kind: "ew", shape: I3 }), lin(down, P + "." + down, I, H, I3, bias, conv1d)]);
}

/** Token embedding：path 是權重名稱 */
export const embedding = (s, x, path, label = "Token Embedding") =>
  op(label, { kind: "emb", shape: x, sub: `${s.V} × ${s.H}`, w: [[path, [s.V, s.H]]] });

/** LM head：tie = true 時沒有自己的權重 */
export function lmHead(s, x, { path = "lm_head.weight", note = "" } = {}) {
  const [B, T] = x;
  return op("LM Head", { kind: "emb", shape: [B, T, s.V], sub: s.tie ? `${s.H} → ${s.V} · 與 embedding 共用權重` : `Linear ${s.H} → ${s.V}${note}`, w: s.tie ? [] : [[path, [s.V, s.H]]] });
}

/**
 * 依 layer type 堆疊層，盡量合併成「× n」：
 *   types       每一層的種類，例如 ["sliding","sliding","full",...] 或 ["linear_attention",...,"full_attention"]
 *   makeLayer(type, start, count, path)  畫 count 個連續、同種類的層；path 是權重名稱裡的層號（"{i}" 或實際數字）
 *   special     不能合併、要單獨畫的層（例如只有某一層才有額外結構）
 *   prefix      權重名稱裡層的前綴，例如 "model.layers"
 * 如果種類有週期（例如 3 GDN + 1 Attention），完整週期合併成「Layer Block × n」。
 */
export function layerStack(types, makeLayer, { special = new Set(), prefix = "model.layers", x = null } = {}) {
  const Ln = types.length;
  let P = 0;
  for (let p = 1; p <= 8 && !P; p++) if (types.every((v, j) => j + p >= Ln || v === types[j + p])) P = p;
  const runsOf = (a, b) => {
    const rs = [];
    for (let i = a; i < b; i++) { const last = rs[rs.length - 1];
      if (last && !last.special && !special.has(i) && last.type === types[i]) last.count++;
      else rs.push({ type: types[i], start: i, count: 1, special: special.has(i) }); }
    return rs;
  };
  // 層號：單層直接寫數字；多層用 {i}，起點不是 0 時寫成 {L起點+i}（expectedTensors 會算成起點 + i）
  const draw = r => makeLayer(r.type, r.start, r.count, r.count > 1 ? (r.start ? `{L${r.start}+i}` : "{i}") : String(r.start));
  const drawRel = r => makeLayer(r.type, r.start, r.count, r.count > 1 ? "{i}" : String(r.start));   // Layer Block 裡：之後由 fixIdx 換算
  if (P === 1 && !special.size) return [makeLayer(types[0], 0, Ln, "{i}")];
  if (!P) return runsOf(0, Ln).map(draw);
  const out = [];
  let i = 0;
  const plain = k => { if (k + P > Ln) return false; for (let j = k; j < k + P; j++) if (special.has(j)) return false; return true; };
  while (i < Ln) {
    if (i + P > Ln) { out.push(...runsOf(i, Ln).map(draw)); break; }   // 最後不滿一個週期
    if (!plain(i)) { out.push(...runsOf(i, i + P).map(draw)); i += P; continue; }
    let n = 0; while (i + n * P < Ln && plain(i + n * P)) n++;
    if (n === 1) out.push(...runsOf(i, i + P).map(draw));
    else out.push(grp("Layer Block", { kind: "layer", repeat: n, rvar: "blk", per: P, shape: x,
      sub: `第 ${i + 1}～${i + n * P} 層 · 每組 ${P} 層` }, runsOf(i, i + P).map(drawRel).map(fixIdx(P, i, prefix))));
    i += n * P;
  }
  return out;
}
/* 在「Layer Block」裡，tensor 名稱的層號 = 區塊序號 × 每組層數 + 區塊內位置 */
function fixIdx(per, base, prefix) {
  let offset = base;
  const pre = prefix.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const re = new RegExp(pre + "\\.(\\{i\\}|\\d+)\\.");
  return node => {
    const start = offset, n = node.repeat || 1; offset += n;
    const fix = p => p.replace(re, (m, g) => `${prefix}.{L${start}${g === "{i}" ? "+i" : ""}}.`);
    const visit = nd => { if (nd.w) nd.w = nd.w.map(([p, sh]) => [fix(p), sh]); (nd.c || []).forEach(visit); (nd.b || []).forEach(b => b.c.forEach(visit)); };
    visit(node); return node;
  };
}
