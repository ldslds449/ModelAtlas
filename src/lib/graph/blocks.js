/*
 * 可重複使用的積木：Linear、Norm、RoPE、Attention、MLP、MoE、Embedding、LM Head、層的堆疊。
 * 架構檔（src/archs/*.js）用這些積木組出整張圖；新的架構如果只是參數不同，通常不需要新增積木。
 *
 * 大多數積木的第一個參數 s 是 spec（由架構的 spec() 產生），用到的欄位：
 *   H hidden、nh / nkv / hd attention heads、I intermediate、act 激活、norm "rms"|"layer"、eps、gemma（× (1 + w)）、
 *   situ（{beta, linear}：Kimi K3 的 SiTU-GLU）、gluClamp（SwiGLU 的 gate / up 上限）、
 *   qkNorm、ropeTheta / ropeType / mrope、sliding、attnScale、attnSoftcap、fused、mlpBias、moe
 */
import { op, grp, res, par } from "./ir.js";
import { fmtEps } from "../format.js";

export const ACT = {quick_gelu:"QuickGELU",silu:"SiLU",swish:"SiLU",gelu:"GELU",gelu_new:"GELU (tanh)",gelu_pytorch_tanh:"GELU (tanh)",gelu_fast:"GELU (fast)",relu:"ReLU",relu2:"ReLU²",situ:"SiTU"};
export const actName = a => ACT[a] || a;
export function lin(label, path, inD, outD, inShape, bias, conv1d){
  const w = [[path+".weight", conv1d ? [inD,outD] : [outD,inD]]];
  if (bias) w.push([path+".bias",[outD]]);
  return op(label,{kind:"mm",sub:`Linear ${inD} → ${outD}${bias?" + bias":""}`,shape:[...inShape.slice(0,-1),outD],w});
}
export function normGrp(s,label,path,shape,opt={}){
  const H = shape[shape.length-1], red=[...shape.slice(0,-1),1];
  if (s.norm==="rms"){
    const plus1 = s.gemma || s.centeredNorm;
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

/* attention：o = {P, names:{q,k,v,o}, rope, causal, bias:{qkv,o,k（K 和 Q、V 不同時）}, conv1d, fused:"c_attn"|"qkv_proj", oPath（o_proj 不在 P 底下時）, title, mask:[label, sub]、indexer（先選 token 的節點）+ keys（選中的 token 數）、prefixKv（K、V 前面接上另一趟算好的 cache，值是它的長度）} */
export function attnGrp(s,x,o){
  const [B,T,H]=x, {nh,nkv,hd}=s, qD=nh*hd, kD=nkv*hd, P=o.P, h4=[B,nh,T,hd];
  const memory = o.memory || x, S = o.prefixKv ? `${o.prefixKv}+${memory[1]}` : memory[1], scores = [B,nh,T,o.keys ?? S];
  const vd = o.valueDim ?? hd, vD = nkv * vd, outD = nh * vd, valueOut = [B,nh,T,vd];
  const rep = nkv<nh ? nh/nkv : 1;
  const branch = (lab,n,d,name,isQ,isV) => {
    const input = isQ ? x : memory, length = input[1];
    const dim = isV ? vd : hd, sh=[B,n,length,dim], steps=[];
    const normName = (isQ ? o.qNormName : o.kNormName) ?? `${isQ ? "q" : "k"}${o.qkNormSuffix || "_norm"}`;
    if (!isQ && o.sharedKv) {
      steps.push(op("Reuse KV", {kind:"sh",shape:sh}));
    } else {
      if (!o.fused) steps.push(isV && o.tiedKv ? op("Reuse K projection", {kind:"sh",shape:[B,length,d]})
        : lin(`${name}`,P+"."+name,input[2],isQ && o.qGate ? 2*d : d,input,isQ || isV ? o.bias.qkv : o.bias.k ?? o.bias.qkv,o.conv1d));
      if (isQ && o.qGate) steps.push(op("split → query, gate", {kind:"sh",shape:[B,T,d],sub:`各 ${d} 維`}));
      if (!isV && s.qkNorm && o.qkNormBeforeSplit)
        steps.push(normGrp(s, normName + " (RMSNorm)", P + "." + normName, [B,T,d]));
      steps.push(headSplit(n,dim,input));
      if (isV && o.valueScale) steps.push(op(`× ${o.valueScale}`, {kind:"ew",shape:sh}));
      if (!isV && s.qkNorm && !o.qkNormBeforeSplit)
        steps.push(normGrp(s, normName + " (RMSNorm)", P + "." + normName, sh));
      if (!isV && o.qkPreNorm) {   // Muse：沒有權重的 QK-Norm 在 RoPE 之前，Q 另外乘一個固定倍率
        steps.push(op("RMSNorm（無權重）", {kind:"norm",shape:sh}));
        if (isQ && o.qkPreNorm.scale) steps.push(op(`× ${o.qkPreNorm.scale}`, {kind:"ew",shape:sh,sub:"固定的 QK 倍率"}));
      }
      if (isV && o.vNorm) steps.push(op("RMSNorm（無權重）", {kind:"norm",shape:sh}));
      if (!isV && o.rope) {
        const rotary = o.rotaryDim;
        if (rotary && rotary < hd) {
          steps.push(ropeGrp(s,[B,n,T,rotary]));
          steps.push(op("Concat rotary + passthrough", {kind:"sh",shape:sh,sub:`${rotary} + ${hd - rotary}`}));
        } else steps.push(ropeGrp(s,sh));
      }
      if (isQ && o.queryScale) steps.push(op("依位置調整 query 尺度", {kind:"ew",shape:sh,
        w:[[P+".softmax_scaling.scale",[nh]],[P+".softmax_scaling.bias",[nh]]]}));
      if (!isV && o.weightlessQkNorm) steps.push(op("RMSNorm（無權重）", {kind:"norm",shape:sh}));
    }
    if (!isQ && o.prefixKv) steps.push(op("接上 encoder 的 KV", {kind:"sh",shape:[B,n,S,dim],sub:"encoder 算好的 KV cache，只讀不寫"}));
    if (!isQ && rep>1) steps.push(op("repeat_kv",{kind:"sh",shape:[B,nh,S,dim],sub:`每個 KV head 複製 ${rep} 份`}));
    return {label:lab,c:steps};
  };
  const scale = s.attnScale ? `× ${s.attnScale}^-0.5` : `÷ √${hd}`;
  const steps = [
    o.fused && lin(`${o.fused} (QKV 合併)`,P+"."+o.fused,H,qD+kD+vD,x,o.bias.qkv,o.conv1d),
    o.fused && op("split → Q, K, V",{kind:"sh",sub:`${qD} / ${kD} / ${vD}`,shape:[B,T,qD]}),
    par([branch("Q",nh,qD,o.names.q,true,false),branch("K",nkv,kD,o.names.k,false,false),branch("V",nkv,vD,o.names.v,false,true)]),
    o.indexer,
    op(o.keys ? "Q · Kᵀ（只算選中的 token）" : "Q · Kᵀ",{kind:"mm",shape:scores,sub:"attention scores"}),
    !o.unscaled && op(scale,{kind:"ew",shape:scores}),
    o.scoreBias,
    s.attnSoftcap && op("soft-cap",{kind:"ew",shape:scores,sub:`${s.attnSoftcap} · tanh(x / ${s.attnSoftcap})`}),
    o.mask ? op(o.mask[0],{kind:"ew",shape:scores,sub:o.mask[1]})
    : op(o.causal?"+ causal mask":"+ padding mask",{kind:"ew",shape:scores,sub:o.causal?(s.sliding?`sliding window ${s.sliding}${s.slidingPattern?`（每 ${s.slidingPattern} 層有 1 層看全部）`:""}`:"只看自己和之前的 token"):"雙向，遮掉 padding"}),
    o.sinks && op("Append attention sink", {kind:"ew",shape:[B,nh,T,"T+1"],w:[[P+"."+(o.sinkName || "sinks"),[nh]]]}),
    op("softmax",{kind:"sm",shape:o.sinks?[B,nh,T,"T+1"]:scores}),
    o.sinks && op("Drop sink probability",{kind:"sh",shape:[B,nh,T,T]}),
    op("· V",{kind:"mm",shape:valueOut}),
    o.attnGate && par([
      { label:"Attention", c:[op("Attention output", {kind:"sh",shape:h4})] },
      { label:"Gate", c:[lin(o.attnGateName || "gate_proj", P+"."+(o.attnGateName || "gate_proj"), H, o.attnGate, x, false),
        op("sigmoid", {kind:"ew",shape:[B,T,o.attnGate]})] },
    ]),
    o.attnGate && op("× attention gate", {kind:"ew",shape:h4}),
    op("transpose + reshape",{kind:"sh",shape:[B,T,outD],sub:`${nh} heads 合併`}),
    o.qGate && op("⊙ sigmoid(gate)",{kind:"ew",shape:[B,T,outD],sub:"output gate（來自 q_proj 的另一半）"}),
    lin(o.oLabel||o.names.o,o.oPath||P+"."+o.names.o,outD,H,[B,T,outD],o.bias.o,o.conv1d)
  ];
  const kind = nkv===nh ? `MHA · ${nh} heads` : nkv===1 ? `MQA · ${nh} Q heads` : `GQA · ${nh} Q / ${nkv} KV heads`;
  return grp(o.title||"Self-Attention",{kind:"attn",shape:x,sub:`${kind} · head_dim ${hd}`},steps);
}
export function gatedMlp(s,x,P,I,names,title,o={}){
  const H = x.at(-1), out = o.out ?? H, a=actName(s.act), I3=[...x.slice(0,-1),I], nm = names||{gate:"gate_proj",up:"up_proj",down:"down_proj"};
  const glu = s.situ ? "SiTU-GLU" : /gelu/i.test(s.act) ? "GeGLU" : "SwiGLU";
  const pre = s.fused && !o.noFuse ? [lin("gate_up_proj (合併)",P+".gate_up_proj",H,2*I,x,s.mlpBias), op("split → gate, up",{kind:"sh",shape:I3})] : [];
  const gb = s.fused && !o.noFuse ? [op(a,{kind:"ew",shape:I3})] : [lin(nm.gate,P+"."+nm.gate,H,I,x,s.mlpBias),op(a,{kind:"ew",shape:I3})];
  const ub = s.fused && !o.noFuse ? [op("(up)",{kind:"sh",shape:I3})] : [lin(nm.up,P+"."+nm.up,H,I,x,s.mlpBias)];
  const clipped = s.swigluAlpha != null;
  if (clipped) {
    gb.splice(-1, 1, op("clip(gate) × sigmoid(α × clip(gate))", { kind: "ew", shape: I3,
      sub: `α = ${s.swigluAlpha} · 上限 ${s.swigluLimit}` }));
    ub.push(op("clip(up) + 1", { kind: "ew", shape: I3, sub: `範圍 ±${s.swigluLimit}` }));
  }
  if (s.situ) {
    gb.splice(-1, 1, op("SiTU(gate)", { kind: "ew", shape: I3, sub: `${s.situ.beta} · tanh(g / ${s.situ.beta}) · sigmoid(g)` }));
    if (s.situ.linear) ub.push(op("tanh 限制 up", { kind: "ew", shape: I3, sub: `${s.situ.linear} · tanh(u / ${s.situ.linear})` }));
  }
  if (s.gluClamp) {
    gb.push(op(`gate 上限 ${s.gluClamp}`, { kind: "ew", shape: I3 }));
    ub.push(op(`up 限制在 ±${s.gluClamp}`, { kind: "ew", shape: I3 }));
  }
  return grp(title||"MLP",{kind:"mlp",shape:[...x.slice(0,-1),out],sub:`${glu} · ${H} → ${I} → ${out}`,repeat:o.repeat,rvar:o.rvar},[
    pre, par([{label:"GATE",c:gb},{label:"UP",c:ub}]),
    op("gate ⊙ up",{kind:"ew",shape:I3,sub:"逐元素相乘"}),
    lin(nm.down,P+"."+nm.down,I,out,I3,s.mlpBias)]);
}
export function gptOssMoe(s, x, P) {
  const [B,T,H] = x, {E,k,I} = s.moe, expert = P + ".experts";
  return grp("MoE", {kind:"mlp",shape:x,sub:`${E} experts · top-${k}`}, [
    lin("router", P+".router", H, E, x, true),
    op("top-k → softmax", {kind:"sm",shape:[B,T,k]}),
    op("Gate / up projections", {kind:"mm",shape:[B,T,k,2*I],w:[[expert+".gate_up_proj",s.mxfp4?[E,2*I,H]:[E,H,2*I]],[expert+".gate_up_proj_bias",[E,2*I]]]}),
    op("Clamped SwiGLU", {kind:"ew",shape:[B,T,k,I],sub:`gate × sigmoid(1.702 × gate) × (up + 1) · clamp ${s.swigluLimit}`}),
    op("Down projection", {kind:"mm",shape:[B,T,k,H],w:[[expert+".down_proj",s.mxfp4?[E,H,I]:[E,I,H]],[expert+".down_proj_bias",[E,H]]]}),
    op("加權相加", {kind:"ew",shape:x}),
  ]);
}

export function mlaGrp(s, x, path, options = {}) {
  const [B,T,H] = x, {nh} = s, {qRank,kvRank,nope,rotary,value} = s.mla;
  const q = [B,nh,T,nope+rotary], v = [B,nh,T,value], rope = [B,1,T,rotary];
  const scores = [B,nh,T,options.keys ?? (options.dsa ? `min(T,${options.dsa.topk})` : T)];
  const qLow = [B,T,qRank], kvLow = [B,T,kvRank], qWidth = nh*(nope+rotary), kvWidth = nh*(nope+value);
  return grp("Multi-head Latent Attention", {kind:"attn",shape:x,sub:`KV latent ${kvRank} · RoPE key ${rotary}`}, [
    par([
      {label:"Q",c:[
        ...(qRank ? [lin("q_a_proj",path+".q_a_proj",H,qRank,x,s.qkvBias),
          normGrp(s,"Q latent RMSNorm",path+".q_a_layernorm",qLow), s.mla.scaleLatent && op(`× √(${H}/${qRank})`, {kind:"ew",shape:qLow}),
          lin("q_b_proj",path+".q_b_proj",qRank,qWidth,qLow,false)]
          : [lin("q_proj",path+".q_proj",H,qWidth,x,false)]),
        rotary > 0 && options.rope !== false && ropeGrp(s,[B,nh,T,rotary]), op("Concat Q", {kind:"sh",shape:q}),
        options.queryScale && op("依位置調整 query 尺度", { kind: "ew", shape: q,
          w: [[path + ".softmax_scaling.scale", [nh]], [path + ".softmax_scaling.bias", [nh]]] }),
      ]},
      {label:"KV",c:[
        options.sharedKv ? op("沿用較早層的壓縮 KV", { kind: "sh", shape: [B,T,kvRank+rotary] }) : [
          lin("kv_a_proj_with_mqa",path+".kv_a_proj_with_mqa",H,kvRank+rotary,x,s.qkvBias),
          op("Split KV latent and shared key", {kind:"sh",shape:kvLow}),
          normGrp(s,"KV latent RMSNorm",path+".kv_a_layernorm",kvLow), s.mla.scaleLatent && op(`× √(${H}/${kvRank})`, {kind:"ew",shape:kvLow}),
          rotary > 0 && options.rope !== false && ropeGrp(s,rope),
          op("KV cache", {kind:"sh",shape:[B,T,kvRank+rotary],sub:"壓縮 KV 與共用位置 key"}),
        ],
        lin("kv_b_proj",path+".kv_b_proj",kvRank,kvWidth,kvLow,false),
        op("Split K / V · 加上 RoPE key", {kind:"sh",shape:q}),
      ]},
    ]),
    options.indexer ?? (options.dsa && sparseIndexer(s, x, path + ".indexer", options.dsa)),
    op("Q · Kᵀ", {kind:"mm",shape:scores}),
    op(options.mask ?? "縮放 + causal mask", {kind:"ew",shape:scores}),
    options.sink && op("Append attention sink", {kind:"sm",shape:scores,sub:"每個 head 一個可學習的 logit",w:[[path+options.sink,[nh]]]}),
    op("softmax", {kind:"sm",shape:scores}),
    op("· V", {kind:"mm",shape:v}),
    options.postmix,
    options.outputGate && op(options.gateLabel ?? "× sigmoid(g_proj)", { kind: "ew", shape: v, sub: options.gateSub,
      w: [[path + "." + (options.gateName ?? "g_proj") + ".weight", [options.gatePerHead ? nh : nh * value, options.gateIn ?? H]]] }),
    op("合併 attention heads", {kind:"sh",shape:[B,T,nh*value]}),
    lin("o_proj",path+".o_proj",nh*value,H,[B,T,nh*value],s.oBias),
  ]);
}

export function sparseIndexer(s, x, path, { heads, width, topk, reuse, inputNorm, pool, tail, noScale, keyNorm, always }) {
  const [B,T,H] = x, qWidth = inputNorm ? H : s.mla.qRank;
  const top = [B,T,`min(T,${topk})`], norm = { norm: "layer", eps: 1e-6 };
  if (reuse) return op("沿用較早層的 token 索引", { kind: "sh", shape: top });
  const G = pool ? `T/${pool}` : T;
  return grp(pool ? "Block-pooled Lightning Indexer" : "Sparse Attention Indexer", { kind: "attn", shape: top,
    sub: pool ? `${heads} heads × ${width} 維 · 每 ${pool} 個 token 併成 1 個 key · 選 ${topk / pool} 組 = ${topk} token` : `${heads} heads × ${width} 維 · 選 ${topk} token` }, [
    par([
      { label: "Q", c: [inputNorm && normGrp(norm, "Query LayerNorm", path + ".q_input_norm", x),
        lin("wq_b", path + ".wq_b", qWidth, heads * width, [B,T,qWidth], false),
        inputNorm && !noScale && op("依位置調整 query 尺度", { kind: "ew", shape: [B,heads,T,width],
          w: [[path + ".softmax_scaling.scale", [heads]], [path + ".softmax_scaling.bias", [heads]]] })] },
      { label: "K", c: [lin("wk", path + ".wk", H, width, x, false),
        normGrp(keyNorm === "rms" ? { norm: "rms", eps: 1e-6 } : norm, keyNorm === "rms" ? "Key RMSNorm" : "Key LayerNorm", path + ".k_norm", [B,T,width])] },
      pool && { label: "Pool gate", c: [op("index_kpool_compress_gate", { kind: "mm", shape: [B,T,width], sub: `Linear ${H} → ${width}：每個 token 每一維的權重`,
        w: [[path + ".index_kpool_compress_gate", [width,H]]] })] },
      { label: "權重", c: [lin("weights_proj", path + ".weights_proj", H, heads, x, false)] },
    ].filter(Boolean)),
    pool && op(`每 ${pool} 個 token 加權平均成 1 個 key`, { kind: "ew", shape: [B,G,width],
      sub: `組內 softmax(gate + 組內位置 bias)，逐維加權`, w: [[path + ".index_kpool_compress_ape", [pool,width]]] }),
    op(pool ? "Σ_h w_h · ReLU(q_h · k̄)" : "計算索引分數並沿 head 加權相加", { kind: "mm", shape: [B,T,G], sub: pool ? "每個 query 對每一組打分" : undefined }),
    op(pool ? `選 top-${topk / pool} 組 → 展開成 ${topk} 個 token` : "選出 causal top-k token", { kind: "sh", shape: top,
      sub: pool && tail ? `還沒湊滿 ${pool} 個的最後一組不打分，直接加選（最多再多 ${pool - 1} 個）` : always }),
  ]);
}

export function moeGrp(s,x,P){
  const [B,T,H]=x, m=s.moe, nm = m.mixtral ? {gate:"w1",up:"w3",down:"w2"} : null;
  const base = m.mixtral ? P.replace(/\.mlp$/,".block_sparse_moe") : P;
  return grp("MoE",{kind:"mlp",shape:x,sub:`${m.E} experts${m.zero?` + ${m.zero} 個 identity`:""} · 每個 token 用 top-${m.k}`},[
    lin("router",base+(m.routerPath ?? (m.transposeExperts?".router":".gate")),H,m.E+(m.zero??0),x,false),
    op(m.transposeExperts ? "top-k → sigmoid" : `${m.router==="sigmoid"?"sigmoid":"softmax"} → top-k`,{kind:"sm",shape:[B,T,m.k],
      sub:`${m.nGroup?`先選 ${m.topkGroup} 組（共 ${m.nGroup} 組），`:""}選出 ${m.k} 個 expert 和權重${m.normTopk?"，再正規化成總和 1":""}${m.correctionBias?"；偏差只用於選擇 expert":""}`,
      w:m.correctionBias?[[base+(m.correctionPath || ".e_score_correction_bias"),m.correctionShape ?? [m.E]]]:undefined}),
    par([
      {label:"ROUTED",c:m.stacked ? [
        m.transposeExperts && op("× router 權重", {kind:"ew",shape:[B,T,m.k,H]}),
        op("gate_up_proj", {kind:"mm",shape:[B,T,m.k,2*m.I],w:[[base+".experts.gate_up_proj",m.inOutExperts?[m.E,H,2*m.I]:[m.E,2*m.I,H]]]}),
        op("SwiGLU", {kind:"ew",shape:[B,T,m.k,m.I]}),
        op("down_proj", {kind:"mm",shape:[B,T,m.k,H],w:[[base+".experts.down_proj",m.inOutExperts?[m.E,m.I,H]:[m.E,H,m.I]]]}),
      ] : [gatedMlp(s,x,base+".experts.{e}",m.I,m.expertNames || nm,"Expert",{repeat:m.E,rvar:"e",noFuse:true})]},
      m.zero && {label:"IDENTITY",c:[op("直接傳出輸入",{kind:"sh",shape:x,sub:`${m.zero} 個 identity expert，沒有權重也不用計算`})]},
      ...(m.sharedByModality ?? []).map(([name, label]) => ({ label: `SHARED（${label}）`, c: [gatedMlp(s, x, `${base}${m.sharedName}.${name}`, m.sharedI, null, `Shared Expert（${label}）`, { noFuse: true })] })),
      m.sharedI && !m.sharedByModality && {label:"SHARED",c:[gatedMlp(s,x,base+(m.sharedName || ".shared_expert"),m.sharedI,null,"Shared Expert",{noFuse:true}),
        m.sharedGate && lin("shared_expert_gate",base+".shared_expert_gate",H,1,x,false),
        m.sharedGate && op("× sigmoid(gate)",{kind:"ew",shape:x})]}
    ].filter(Boolean)),
    op(m.transposeExperts?"相加":"加權相加",{kind:"ew",shape:x,sub:`top-${m.k} 輸出${m.transposeExperts?"":" × router 權重"}${m.sharedI?" + shared":""}`})]);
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
 *   offset      types 只是整個模型的一段時，第一層的層號（循環模型的前段 / 核心 / 後段分開畫）
 * 如果種類有週期（例如 3 GDN + 1 Attention），完整週期合併成「Layer Block × n」。
 */
export function layerStack(types, makeLayer, { special = new Set(), prefix = "model.layers", x = null, offset = 0 } = {}) {
  const Ln = types.length;
  // 週期：先找整串都重複的；找不到時允許前面最多 4 層不規則（例如前兩層的結構不同），
  // 但後面那段要是真的交錯（週期 ≥ 2）；後面全部同一種時照原本的方式畫成一列「× n」
  const periodFrom = a => { for (let p = 1; p <= 8; p++) if (Ln - a >= 2 * p && types.every((v, j) => j < a || j + p >= Ln || v === types[j + p])) return p; return 0; };
  let P = periodFrom(0), A = 0;
  for (let a = 1; a <= 4 && !P; a++) { const p = periodFrom(a); if (p > 1) { P = p; A = a; } }
  const runsOf = (a, b) => {
    const rs = [];
    for (let i = a; i < b; i++) { const last = rs[rs.length - 1];
      if (last && !last.special && !special.has(i) && last.type === types[i]) last.count++;
      else rs.push({ type: types[i], start: i, count: 1, special: special.has(i) }); }
    return rs;
  };
  // 層號：單層直接寫數字；多層用 {i}，起點不是 0 時寫成 {L起點+i}（expectedTensors 會算成起點 + i）
  const draw = r => { const at = r.start + offset; return makeLayer(r.type, at, r.count, r.count > 1 ? (at ? `{L${at}+i}` : "{i}") : String(at)); };
  const drawRel = r => makeLayer(r.type, r.start + offset, r.count, r.count > 1 ? "{i}" : String(r.start));   // Layer Block 裡：之後由 fixIdx 換算
  if (P === 1 && !A && !special.size) return [makeLayer(types[0], offset, Ln, offset ? `{L${offset}+i}` : "{i}")];
  if (!P) return runsOf(0, Ln).map(draw);
  const out = runsOf(0, A).map(draw);
  let i = A;
  const plain = k => { if (k + P > Ln) return false; for (let j = k; j < k + P; j++) if (special.has(j)) return false; return true; };
  while (i < Ln) {
    if (i + P > Ln) { out.push(...runsOf(i, Ln).map(draw)); break; }   // 最後不滿一個週期
    if (!plain(i)) { out.push(...runsOf(i, i + P).map(draw)); i += P; continue; }
    let n = 0; while (i + n * P < Ln && plain(i + n * P)) n++;
    if (n === 1) out.push(...runsOf(i, i + P).map(draw));
    else out.push(grp("Layer Block", { kind: "layer", repeat: n, rvar: "blk", per: P, shape: x,
      sub: `第 ${offset + i + 1}～${offset + i + n * P} 層 · 每組 ${P} 層` }, runsOf(i, i + P).map(drawRel).map(fixIdx(P, i + offset, prefix))));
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

/**
 * Joint Schema Head（Cloudflare Clef）：取代 LM Head，對「一組問題的每個選項」各輸出一個 logit。
 *   j = joint_head_config：{hidden_size, width, routing_layers, layers, heads, feedforward}
 *   權重來自另一個檔案 joint_head.safetensors，名稱沒有前綴；lm_head.weight 只拿來查選項詞的向量
 * Q = 問題數，O = 所有問題的選項總數。
 */
export function jointSchemaHead(s, x, j, { lmPath = null } = {}) {
  const [B, T] = x, { width: W, feedforward: F, heads, routing_layers: R, layers: N } = j, H = s.H;
  const ln = (label, path, shape) => normGrp({ norm: "layer", eps: 1e-5 }, label, path, shape);
  const mha = (label, path, shape, sub) => op(label, { kind: "attn", shape, sub: `${heads} heads · ${sub}`,
    w: [[path + ".in_proj_weight", [3 * W, W]], [path + ".in_proj_bias", [3 * W]], [path + ".out_proj.weight", [W, W]], [path + ".out_proj.bias", [W]]] });
  const ffn = (path, a, b, shape) => [lin("Linear", `${path}${a}`, W, F, shape, true), op("GELU", { kind: "ew", shape: [...shape.slice(0, -1), F] }), lin("Linear", `${path}${b}`, F, W, [...shape.slice(0, -1), F], true)];
  const O = [B, "O", W], Q = [B, "Q", W], mem = [B, T, W];
  return grp("Joint Schema Head", { kind: "layer", shape: [B, "O"], sub: `width ${W} · ${R} 層證據路由 + ${N} 層問題 decoder` }, [
    ln("LayerNorm", "hidden_norm", x),
    par([
      { label: "記憶：整段輸入", c: [lin("memory_projection", "memory_projection", H, W, x, false)] },
      { label: "選項", c: [
        op("選項文字的 hidden 取平均", { kind: "ew", shape: [B, "O", H], sub: "每個選項一個向量" }),
        op("選項詞向量", { kind: "emb", shape: [B, "O", H], sub: `查 LM Head 權重的那幾列，取平均${lmPath ? "" : "（與 embedding 共用）"}`, w: lmPath ? [[lmPath, [s.V, H]]] : [] }),
        op("三個投影相加", { kind: "mm", shape: O, sub: `選項 hidden + 選項詞 + 所屬問題，各 ${H} → ${W}`,
          w: [["option_context_projection.weight", [W, H]], ["option_lexical_projection.weight", [W, H]], ["option_question_projection.weight", [W, H]]] }),
      ] },
      { label: "問題", c: [op("問題文字的 hidden 取平均", { kind: "ew", shape: [B, "Q", H], sub: "每個問題一個向量" })] },
    ]),
    grp("Evidence Routing", { kind: "layer", shape: O, repeat: R, rvar: "j", sub: "每個選項到輸入裡找證據" }, [
      res(ln("LayerNorm", "evidence_layers.{j}.query_norm", O), ln("LayerNorm", "evidence_layers.{j}.memory_norm", mem),
        mha("Cross-Attention", "evidence_layers.{j}.attention", O, "選項 → 記憶")),
      res(ln("LayerNorm", "evidence_layers.{j}.feedforward_norm", O), ffn("evidence_layers.{j}.feedforward", ".0", ".3", O)),
    ]),
    op("問題欄位", { kind: "mm", shape: Q, sub: "問題投影 + 選項摘要（依問題加權）+ 最後一個 token + 題型",
      w: [["question_projection.weight", [W, H]], ["option_summary_norm.weight", [W]], ["option_summary_norm.bias", [W]],
        ["global_projection.weight", [W, H]], ["type_embedding.weight", [3, W]]] }),
    grp("Field Decoder Layer", { kind: "layer", shape: Q, repeat: N, rvar: "k", sub: "問題彼此對照，再回頭讀輸入" }, [
      res(ln("LayerNorm", "layers.{k}.norm1", Q), mha("Self-Attention（MHA）", "layers.{k}.self_attn", Q, "問題之間")),
      res(ln("LayerNorm", "layers.{k}.norm2", Q), mha("Cross-Attention", "layers.{k}.multihead_attn", Q, "問題 → 記憶")),
      res(ln("LayerNorm", "layers.{k}.norm3", Q), ffn("layers.{k}.linear", "1", "2", Q)),
    ]),
    par([
      { label: "問題", c: [ln("LayerNorm", "field_norm", Q)] },
      { label: "選項", c: [ln("LayerNorm", "option_norm", O)] },
    ]),
    par([
      { label: "joint 分數", c: [
        op("cosine × scale", { kind: "ew", shape: [B, "O"], sub: "問題欄位和選項的 cosine", w: [["joint_logit_scale", []]] }),
        op("residual scorer", { kind: "mlp", shape: [B, "O"], sub: `[f, o, f⊙o, |f−o|] ${4 * W} → ${W} → GELU → 1`,
          w: [["residual_scorer.0.weight", [W, 4 * W]], ["residual_scorer.0.bias", [W]], ["residual_scorer.3.weight", [1, W]], ["residual_scorer.3.bias", [1]]] }),
      ] },
      { label: "先驗分數", c: [op("選項詞 · 問題 cosine × scale", { kind: "ew", shape: [B, "O"], sub: "不經過 head 的 transformer", w: [["prior_logit_scale", []]] })] },
    ]),
    op("先驗 + σ(gate) × joint", { kind: "ew", shape: [B, "O"], w: [["residual_gate", []]] }),
  ]);
}
