/* Qwen4 / Qwen3.8-Flash-Next（qwen4、qwen4_moe、qwen4_exp），以及結構相同的 Agnes 3.1（agnes_moe、agnes_pro；
   官方 modeling 檔註明是改名的版本，層的種類叫 agnes_delta_attention / agnes_global_attention）
   依照 Transformers 的 modeling_qwen4*.py：
   - residual 拆成 hc_count 條 stream，每個 block 前用 Gated Residual (GR) 讀、後面寫回
   - layer_types：linear_attention = Gated DeltaNet，indexed_attention = (Qwen Sparse) Attention
   - ple_layer_ids 指定的層，在 GR 之前把 n-gram embedding 注入 stream
   - 最後用不寫回的 GR 合併所有 stream，沒有 final norm
   - 所有 RMSNorm 都是 zero-centered：x̂ · (1 + w) */
import { op, grp, res, par, root } from "../lib/graph/ir.js";
import { makeKv, kvAt } from "../lib/kvcache.js";
import { k } from "../lib/keypointTopics.js";
import { lin, gatedMlp, actName, layerStack, moeGrp } from "../lib/graph/blocks.js";
import { fmtP, fmtEps, fmtBytes } from "../lib/format.js";

function isPrime(n){ if(n<2) return false; if(n%2===0) return n===2; for(let d=3;d*d<=n;d+=2) if(n%d===0) return false; return true; }
export function ngramVocab(s,pleIndex){
  // 與 Qwen4ExpTextNGramEmbedding 相同：每個 hash head 用不同的質數大小，合併後補到 divisor 的倍數
  const nheads = (s.ngram-1)*s.headsPerNgram;
  let total = 0, p = s.ngramBase - 1;
  for (let h=0; h<pleIndex*nheads; h++){ p++; while(!isPrime(p)) p++; }
  for (let h=0; h<nheads; h++){ p++; while(!isPrime(p)) p++; total += p; }
  return Math.ceil(total / s.ngramDiv) * s.ngramDiv;
}
export function q4Norm(label,path,dim,shape,opt={}){
  return op(label,{kind:"norm",shape,sub:opt.sub||"zero-centered：x̂ · (1 + w)",w:[[path+".weight",[dim]]]});
}
export function grRead(s,P,x,label,combine){
  const [B,T,H]=x, n=s.hc, HW=[B,T,`${n}×${H}`];
  return grp(label,{kind:"norm",shape:x,sub:combine?`讀 ${n} 條 stream → block 輸入，並算出寫回權重`:`把 ${n} 條 stream 合併成一條`},[
    op("group RMSNorm",{kind:"norm",shape:HW,sub:`每條 stream 各自 normalize（${n} 組 γ）`,w:[[P+".hc_norm.weight",[n*H]]]}),
    par([
      {label:"READ GATE",c:[
        lin("input_mix_weight_down",P+".input_mix_weight_down",n*H,s.hcRank,HW,false),
        op(`÷ ${n} → SiLU`,{kind:"ew",shape:[B,T,s.hcRank]}),
        lin("input_mix_weight_up",P+".input_mix_weight_up",s.hcRank,n*H,[B,T,s.hcRank],false),
        op("sigmoid → G",{kind:"ew",shape:HW,sub:"每條 stream、每個 channel 一個 gate"})]},
      combine && {label:"WRITE WEIGHT",c:[
        lin("block_inject_weight",P+".block_inject_weight",n*H,n,HW,false),
        op(`2 · sigmoid(x / ${n}) → s`,{kind:"ew",shape:[B,T,n],sub:"寫回時每條 stream 的倍率"})]}
    ].filter(Boolean)),
    op(`mean(G ⊙ R̂) over ${n} streams`,{kind:"ew",shape:x,sub:"block 的輸入 x"})]);
}
export function q4Gdn(s,P,x){
  const [B,T,H]=x, l=s.lin, kd=l.nk*l.dk, vd=l.nv*l.dv, cd=2*kd+vd;
  return grp("Gated DeltaNet",{kind:"attn",shape:x,sub:`linear attention · ${l.nk} K / ${l.nv} V heads · ${l.dk}/${l.dv} dim`},[
    par([
      {label:"Q K V",c:[
        s.fusedGdn ? op("in_proj_qkvz / in_proj_ba → split",{kind:"mm",shape:[B,T,cd],sub:"依 K head 分組拆出 q、k、v、z、β、decay",w:[[P+".in_proj_qkvz.weight",[cd+vd,H]],[P+".in_proj_ba.weight",[2*l.nv,H]]]}) : lin("in_proj_qkv",P+".in_proj_qkv",H,cd,x,false),
        op(`causal conv1d (k=${l.conv}) + SiLU`,{kind:"ew",shape:[B,T,cd],sub:"depthwise，每個 channel 各自卷積",w:[[P+".conv1d.weight",[cd,1,l.conv]]]}),
        op("split → q, k, v",{kind:"sh",shape:[B,T,l.nv,l.dv],sub:`q,k: ${l.nk}×${l.dk} · v: ${l.nv}×${l.dv}`}),
        op("L2Norm(q), L2Norm(k)",{kind:"ew",shape:[B,T,l.nk,l.dk]})]},
      {label:"β · DECAY",c:[
        !s.fusedGdn && lin("in_proj_b",P+".in_proj_b",H,l.nv,x,false),
        op("β = sigmoid(b)",{kind:"ew",shape:[B,T,l.nv],sub:"寫入強度"}),
        !s.fusedGdn && lin("in_proj_a",P+".in_proj_a",H,l.nv,x,false),
        op("g = −exp(A) · softplus(a + dt_bias)",{kind:"ew",shape:[B,T,l.nv],sub:"α = exp(g)，記憶衰減",w:[[P+".A_log",[l.nv]],[P+".dt_bias",[l.nv]]]})]},
      {label:"OUTPUT GATE",c:[s.fusedGdn ? op("z（來自 in_proj_qkvz）",{kind:"sh",shape:[B,T,vd]}) : lin("in_proj_z",P+".in_proj_z",H,vd,x,false)]}
    ]),
    op("gated delta rule",{kind:"mm",shape:[B,T,l.nv,l.dv],sub:"S = α(I − β k kᵀ) S + β k vᵀ · y = Sᵀ q"+(l.nv>l.nk?` · K heads 共用給 ${l.nv/l.nk} 個 V heads`:"")}),
    op(`RMSNorm(y) ⊙ ${s.outGate}(z)`,{kind:"norm",shape:[B,T,vd],sub:"每個 head 各自 normalize",w:[[P+".norm.weight",[l.dv]]]}),
    lin("out_proj",P+".out_proj",vd,H,[B,T,vd],false)]);
}
export function q4Attn(s,P,x){
  const [B,T,H]=x, {nh,nkv,hd}=s, rep=nh/nkv, q=s.qsa, K = q ? "K" : "T";
  const rope = (sh)=>op(`RoPE（前 ${s.rotaryDim} 維）`,{kind:"rope",shape:sh,sub:`θ = ${s.ropeTheta}${s.ropeType?` · ${s.ropeType} scaling`:""}${s.rotaryDim<hd?" · partial RoPE":""}${s.mrope?` · M-RoPE ${s.mrope.section.join("/")}`:""}`});
  const branches = [
    {label:"Q",c:[lin("q_proj",P+".q_proj",H,nh*hd*2,x,s.attnBias),
      op("split → query, gate",{kind:"sh",shape:[B,nh,T,hd],sub:`各 ${nh}×${hd}`}),
      q4Norm("q_norm",P+".q_norm",hd,[B,nh,T,hd]), rope([B,nh,T,hd])]},
    {label:"K",c:[lin("k_proj",P+".k_proj",H,nkv*hd,x,s.attnBias),
      q4Norm("k_norm",P+".k_norm",hd,[B,nkv,T,hd]), rope([B,nkv,T,hd]),
      rep>1 && op("repeat_kv",{kind:"sh",shape:[B,nh,T,hd],sub:`每個 KV head 複製 ${rep} 份`})]},
    {label:"V",c:[lin("v_proj",P+".v_proj",H,nkv*hd,x,s.attnBias),
      rep>1 && op("repeat_kv",{kind:"sh",shape:[B,nh,T,hd]})]}
  ];
  if (q){
    const I=P+".indexer", nb=`T/${q.ratio}`;
    branches.push({label:"QSA INDEXER",c:[grp("Indexer",{kind:"rope",shape:[B,T,q.budget],sub:`${q.nh} Q heads / ${q.kvh} K head · ${q.hd} dim`},[
      lin("index_qk_proj",I+".index_qk_proj",H,(q.nh+q.kvh)*q.hd,x,false),
      par([
        {label:"Q",c:[q4Norm("q_layernorm",I+".q_layernorm",q.hd,[B,T,q.nh,q.hd]), op("RoPE（token 位置）",{kind:"rope",shape:[B,T,q.nh,q.hd]})]},
        {label:"K",c:[op(`每 ${q.ratio} 個 token 取平均`,{kind:"ew",shape:[B,nb,q.hd],sub:"壓縮成 block key"}),
          q4Norm("k_layernorm",I+".k_layernorm",q.hd,[B,nb,q.hd]), op("RoPE（block 起點位置）",{kind:"rope",shape:[B,nb,q.hd]})]}
      ]),
      op("Σ_h ReLU(q · k̄) / √d",{kind:"mm",shape:[B,T,nb],sub:"只對已完整的 block 打分"}),
      op("top-k blocks",{kind:"sm",shape:[B,T,q.budget],sub:`選 ${q.budget/q.ratio} 個 block（${q.budget} token）+ 尾端未滿的 block`})])]});
  }
  return grp(q?"Qwen Sparse Attention":"Gated Attention",{kind:"attn",shape:x,sub:`${nh} Q / ${nkv} KV heads · head_dim ${hd}${q?` · 每個 query 最多看 ${q.budget} token`:""}`},[
    par(branches),
    op(q?"Q · Kᵀ（只算選中的 token）":"Q · Kᵀ",{kind:"mm",shape:[B,nh,T,K],sub:q?`K ≤ ${q.budget} + ${q.ratio}`:"attention scores"}),
    op(s.bidirectional?`÷ √${hd} + padding mask`:`÷ √${hd} + causal mask`,{kind:"ew",shape:[B,nh,T,K],sub:s.decision?.many?"雙向：文字看整段文字，問題看文字和自己這一題（GDN 層仍是 causal）":s.bidirectional?"雙向：每個 token 都看整個 prompt（GDN 層仍是 causal）":undefined}),
    op("softmax",{kind:"sm",shape:[B,nh,T,K]}),
    op("· V",{kind:"mm",shape:[B,nh,T,hd]}),
    op("transpose + reshape",{kind:"sh",shape:[B,T,nh*hd]}),
    op("⊙ sigmoid(gate)",{kind:"ew",shape:[B,T,nh*hd],sub:"output gate（來自 q_proj 的另一半）"}),
    lin("o_proj",P+".o_proj",nh*hd,H,[B,T,nh*hd],s.attnBias)]);
}
export function q4Ffn(s,P,x){
  const [B,T,H]=x;
  if (!s.moe) return gatedMlp({...s,fused:false,mlpBias:false},x,P,s.I);
  const m=s.moe;
  if (m.separate) return moeGrp(s,x,P);   // 每個 expert 分開存（experts.{e}.gate_proj…），不是疊成一個 tensor
  return grp("MoE",{kind:"mlp",shape:x,sub:`${m.E} experts · top-${m.k}${m.sharedI?" + 1 shared":""}`},[
    op("router",{kind:"mm",shape:[B,T,m.E],sub:`Linear ${H} → ${m.E}`,w:[[P+".gate.weight",[m.E,H]]]}),
    op("softmax → top-k",{kind:"sm",shape:[B,T,m.k],sub:`選 ${m.k} 個 expert${m.normTopk?"，權重重新歸一":""}`}),
    par([
      {label:"ROUTED",c:[grp("Experts",{kind:"mlp",shape:x,badge:`× ${m.E}`,sub:`SwiGLU ${H} → ${m.I} → ${H} · 每個 token 只跑 ${m.k} 個`},[
        op("gate_up_proj",{kind:"mm",shape:[B,T,2*m.I],sub:`每個 expert ${H} → 2×${m.I}`,w:[[P+".experts.gate_up_proj",[m.E,2*m.I,H]]]}),
        op(`${actName(s.act)}(gate) ⊙ up`,{kind:"ew",shape:[B,T,m.I]}),
        op("down_proj",{kind:"mm",shape:x,sub:`每個 expert ${m.I} → ${H}`,w:[[P+".experts.down_proj",[m.E,H,m.I]]]}),
        op("× router 權重，加總",{kind:"ew",shape:x})])]},
      m.sharedI && {label:"SHARED",c:[
        gatedMlp({...s,fused:false,mlpBias:false},x,P+".shared_expert",m.sharedI,null,"Shared Expert"),
        lin("shared_expert_gate",P+".shared_expert_gate",H,1,x,false),
        op("× sigmoid(gate)",{kind:"ew",shape:x})]}
    ].filter(Boolean)),
    op("相加",{kind:"ew",shape:x,sub:"routed + shared"})]);
}
export function q4Ple(s,layerIdx,pleIndex,x){
  const [B,T,H]=x, n=s.hc, HW=[B,T,`${n}×${H}`], P=`model.layers.${layerIdx}.ple`;
  const nheads=(s.ngram-1)*s.headsPerNgram, hdim=s.pleDim/nheads, V=ngramVocab(s,pleIndex);
  return grp("N-gram Embedding (PLE)",{kind:"emb",shape:HW,fixed:true,sub:`只在第 ${layerIdx+1} 層 · 2～${s.ngram}-gram × ${s.headsPerNgram} heads`},[
    op(`取前 ${s.ngram-1} 個 token`,{kind:"io",shape:[B,T,s.ngram],sub:"遇到 EOS 就截斷"}),
    op("hash",{kind:"ew",shape:[B,T,nheads],sub:`XOR(token × 乘數) mod 質數 · ${nheads} 個 hash`}),
    op("查 n-gram 表",{kind:"emb",shape:[B,T,s.pleDim],sub:`${nheads} 個 head × ${hdim} 維，串接`,w:[[`${P}.ple_embedding.${s.pleTable ?? "ngram_embedding"}.weight`,[V,hdim]]]}),
    par([
      {label:"KEY",c:[lin("key_proj",P+".key_proj",s.pleDim,n*H,[B,T,s.pleDim],false), q4Norm("norm_key",P+".norm_key",n*H,HW,{sub:"group RMSNorm"})]},
      {label:"QUERY",c:[q4Norm("norm_query",P+".norm_query",n*H,HW,{sub:"group RMSNorm(residual stream)"})]},
      {label:"VALUE",c:[lin("value_proj",P+".value_proj",s.pleDim,H,[B,T,s.pleDim],false)]}
    ]),
    op("gate = ⟨key, query⟩ / √H",{kind:"mm",shape:[B,T,n,1],sub:"每條 stream 一個值，再取 sign · √|·|"}),
    op("sigmoid(gate) × value",{kind:"ew",shape:HW,sub:"同一個 value 依 gate 寫進每條 stream"}),
    op(`+ dilated conv1d (k=${s.pleConv}, d=${s.ngram}) + SiLU`,{kind:"ew",shape:HW,sub:"作用在 RMSNorm 之後的結果",
      w:[[P+".norm_conv.weight",[n*H]],[P+".conv1d.weight",[n*H,1,s.pleConv]]]})]);
}
function q4Layer(s,type,layerIdx,repeat,x){
  const L = repeat>1 ? "model.layers.{i}" : `model.layers.${layerIdx}`;
  const isLin = type==="linear_attention";
  const pleIdx = s.ple.indexOf(layerIdx+1);
  const block = isLin ? q4Gdn(s,L+".linear_attn",x) : q4Attn(s,L+".self_attn",x);
  const write = (lab)=>op(lab,{kind:"ew",shape:[x[0],x[1],`${s.hc}×${x[2]}`],sub:"R_i ← R_i + s_i · y（每條 stream 各自倍率）"});
  const title = isLin ? "GDN Layer" : (s.qsa ? "QSA Layer" : "Attention Layer");
  return grp(title,{kind:"layer",shape:[x[0],x[1],`${s.hc}×${x[2]}`],repeat:repeat>1?repeat:undefined,rvar:"i",
    sub: repeat>1 ? "" : `第 ${layerIdx+1} 層${pleIdx>=0?" · 含 N-gram Embedding":""}`},[
    pleIdx>=0 && res(q4Ple(s,layerIdx,pleIdx,x)),
    res(grRead(s,L+".attn_hyper_connection",x,"GR Read",true), block, write("GR Write")),
    res(grRead(s,L+".mlp_hyper_connection",x,"GR Read",true), q4Ffn(s,L+".mlp",x), write("GR Write"))
  ]);
}
function buildQwen4(s){
  const B="B",T="T", x=[B,T,s.H];
  return grp("root",{root:true},[
    op("input_ids",{kind:"io",shape:[B,T]}),
    op("Token Embedding",{kind:"emb",shape:x,sub:`${s.V} × ${s.H}`,w:[["model.embed_tokens.weight",[s.V,s.H]]]}),
    op(`複製成 ${s.hc} 條 residual stream`,{kind:"sh",shape:[B,T,`${s.hc}×${s.H}`],sub:"Gated Residual 的展開"}),
    layerStack(s.layerTypes, (type, start, count) => q4Layer(s, type, start, count, x), { special: new Set(s.ple.map(v => v - 1)), x: [x[0], x[1], `${s.hc}×${x[2]}`] }),
    grRead(s,"model.hyper_connection_mixer",x,"GR Mixer",false),
    op("LM Head",{kind:"emb",shape:[B,T,s.V],sub:s.tie?"與 embedding 共用權重":`Linear ${s.H} → ${s.V} · 前面沒有 final norm`,w:s.tie?[]:[["lm_head.weight",[s.V,s.H]]]}),
    op("logits",{kind:"io",shape:[B,T,s.V]}),
    s.mtp && op(`MTP 模組 × ${s.mtp}`,{kind:"io",sub:"speculative decoding 用，權重另存在 mtp.*，未畫出"})
  ]);
}
function qwen4Spec(c,cfg,mt){
  const H=c.hidden_size, L=c.num_hidden_layers, rp=c.rope_parameters||{};
  const hd=c.head_dim ?? H/c.num_attention_heads;
  let types=c.layer_types;
  if (!types){ const iv=c.full_attention_interval??4; types=Array.from({length:L},(_,i)=>(i+1)%iv?"linear_attention":"indexed_attention"); }
  types=types.map(t=>({full_attention:"indexed_attention",agnes_global_attention:"indexed_attention",agnes_delta_attention:"linear_attention"})[t]??t);
  const isMoe = mt.startsWith("qwen4_moe") || mt.startsWith("qwen4_exp") || c.num_experts>0;
  const hasQsa = c.indexer_n_heads!=null || mt.startsWith("qwen4_moe") || (mt.startsWith("qwen4") && !mt.startsWith("qwen4_exp"));
  const pleIds = (c.ple_layer_ids||[]).slice().sort((a,b)=>a-b);
  return {H, L, V:c.vocab_size, nh:c.num_attention_heads, nkv:c.num_key_value_heads, hd,
    act:c.hidden_act||"silu", outGate:c.output_gate_type||c.hidden_act||"silu", eps:c.rms_norm_eps??1e-6, norm:"rms",
    qwenReport: mt.startsWith("qwen4"),
    ropeType: [rp.rope_type].find(t=>t&&t!=="default")??null, ropeTheta: rp.rope_theta ?? c.rope_theta ?? 10000, rotaryDim: Math.round(hd*(rp.partial_rotary_factor ?? c.partial_rotary_factor ?? 1)),
    attnBias:!!c.attention_bias, tie: c.tie_word_embeddings ?? cfg.tie_word_embeddings ?? false, maxPos:c.max_position_embeddings,
    layerTypes:types,
    lin:{nk:c.linear_num_key_heads??16, nv:c.linear_num_value_heads??32, dk:c.linear_key_head_dim??128, dv:c.linear_value_head_dim??128, conv:c.linear_conv_kernel_dim??4},
    hc:c.hc_count??4, hcRank:c.hc_lowrank??320,
    qsa: hasQsa ? {nh:c.indexer_n_heads??4, kvh:c.indexer_kv_heads??1, hd:c.indexer_head_dim??256, budget:c.indexer_budget??2048, ratio:c.indexer_compress_ratio??4} : null,
    moe: isMoe ? {E:c.num_experts??512, k:c.num_experts_per_tok??10, I:c.moe_intermediate_size??512, sharedI:c.shared_expert_intermediate_size??512, normTopk:c.norm_topk_prob??true} : null,
    I:c.intermediate_size,
    ple:pleIds, pleDim:c.ple_embed_dim??H, pleConv:c.ple_conv_kernel_size??4, ngram:c.ngram_size??3, headsPerNgram:c.heads_per_ngram??8,
    ngramBase:c.ngram_vocab_size_base??20000000, ngramDiv:c.make_ngram_vocab_size_divisible_by??128,
    unused:pleIds.map(i=>`model.language_model.layers.${i-1}.ple.ple_embedding.`).flatMap(p=>["layer_multipliers","ngram_heads_offsets","ngram_heads_vocab_sizes"].map(n=>p+n)),   // hash 用的常數，不是學來的權重
    mtp:c.num_mtp_layers ?? c.mtp_num_hidden_layers ?? 0, multimodal:!!cfg.vision_config};
}

const kb = fmtBytes;
export default {
  id: "qwen4",
  name: "Qwen4（GR + Gated DeltaNet + QSA）",
  match: mt => /^(qwen4|agnes_)/.test(mt),
  spec: (c, cfg, { mt }) => qwen4Spec(c, cfg, mt),
  build: buildQwen4,
  /** KV cache 明細（見 lib/kvcache.js）。Gated DeltaNet 層沒有 KV cache，只有固定大小的狀態：
   *  遞迴狀態每個 V head 一個 dk × dv 矩陣（Transformers 的實作以 FP32 存），卷積狀態存最近 kernel 長度的輸入 */
  kv(s) {
    const La = s.layerTypes.filter(t => t !== "linear_attention").length, Lg = s.L - La, l = s.lin, q = s.qsa;
    const convCh = 2 * l.nk * l.dk + l.nv * l.dv;
    return makeKv([
      { name: `${q ? "Qwen Sparse" : "Gated"} Attention 層`, layers: La, elems: 2 * s.nkv * s.hd, what: `2（K 和 V）× ${s.nkv} 個 KV head × head_dim ${s.hd}` },
      q && { name: "QSA indexer 的壓縮 key", layers: La, elems: q.kvh * q.hd / q.ratio, what: `${q.kvh} 個 head × ${q.hd} 維 ÷ 每 ${q.ratio} 個 token 壓成 1 個` },
    ], [
      { name: "Gated DeltaNet 遞迴狀態", layers: Lg, bytes: l.nv * l.dk * l.dv * 4, what: `${l.nv} 個 V head × ${l.dk} × ${l.dv} 的矩陣 × 4 bytes（FP32）` },
      { name: "Gated DeltaNet 卷積狀態", layers: Lg, bytes: convCh * l.conv * 2, what: `${convCh.toLocaleString("en-US")} 個 channel（Q、K 各 ${l.nk}×${l.dk}，V ${l.nv}×${l.dv}）× kernel ${l.conv} × 2 bytes` },
    ], { La, Lg, full: 2 * s.L * s.nkv * s.hd * 2 });
  },
  keyPoints(s, { kv }) {
    const I = [], T = [], C = 131072, { La, Lg } = kv;
    // 推論
    I.push(k("arch", `${s.L} 層裡 ${Lg} 層是 Gated DeltaNet（線性，固定大小的狀態），只有 ${La} 層 ${s.qsa ? "Qwen Sparse Attention" : "Gated Attention"} 需要 KV cache。`));
    I.push(k("mem", `128K context 時 KV cache ≈ ${kb(kvAt(kv, C))}（每 token ${kb(kv.perTok)}）；如果 ${s.L} 層都是 full attention 會是 ${kb(kv.full * C)}。GDN 另有固定的狀態 ${kb(kv.stateTotal)}（每個序列），不隨長度增加。`));
    if (s.qsa) I.push(k("ctx", `QSA 讓每個 query 最多看 ${s.qsa.budget} 個 token${s.qwenReport ? "；技術報告在 1M context 測到 attention prefill 快 7.6×、decode 快 4.9×" : ""}。`));
    if (s.moe) I.push(k("cost", `MoE：${s.moe.E} 個 expert，每個 token 用 ${s.moe.k} 個 + 1 個 shared expert。`));
    if (s.ple.length) { const t = s.ple.reduce((a, _, i) => a + ngramVocab(s, i) * s.pleDim / ((s.ngram - 1) * s.headsPerNgram), 0);
      I.push(k("mem", `第 ${s.ple.join("、")} 層有 N-gram Embedding，查表參數 ${fmtP(t)}。每個 token 只讀幾列，所以表可以放在 CPU 記憶體、非同步預取。`)); }
    if (s.mtp) I.push(k("cost", `有 ${s.mtp} 層 MTP，可以做 speculative decoding（一次猜好幾個 token 再驗證），會重用 QSA 選出的 token。`));
    I.push(k("arch", `Residual 是 ${s.hc} 條 stream，每層之間傳的 hidden state 是 ${s.hc} × ${s.H}。`));
    // 訓練
    T.push(k("stable", `Gated Residual（${s.hc} 條 stream）取代 pre-norm${s.qwenReport ? "；技術報告說 GR 裡的 gate 是訓練穩定性的主要來源" : ""}。最後由 GR Mixer 合併，沒有 final norm。`));
    T.push(k("stable", "所有 RMSNorm 都是 zero-centered（× (1 + w)，w 從 0 開始），搭配 weight decay 時增益會被拉回 1 附近。"));
    T.push(k("arch", `attention 只旋轉前 ${s.rotaryDim} 維（partial RoPE）。`));
    if (s.qwenReport) T.push(k("obj", "優化器（技術報告）：2D 線性權重用 Muon，embedding、n-gram 表、LM head、router 和 GR 的低秩投影用 AdamW。"));
    if (s.mtp) T.push(k("obj", `MTP 也是額外的訓練目標：每個位置多預測後面 ${s.mtp} 個 token。`));
    return { infer: I, train: T };
  },
  sections(s, { yes, attnKind, ffn }) {
    const gdn = s.layerTypes.filter(t => t === "linear_attention").length;
    return [
      ["架構", [["模型類別", s.arch], ["model_type", s.cfgType], ["層數", `${s.L}（${gdn} 層 Gated DeltaNet + ${s.L - gdn} 層 ${s.qsa ? "QSA" : "Attention"}）`],
        ["hidden", s.H], ["residual", `${s.hc} 條 stream（Gated Residual，rank ${s.hcRank}）`], ["vocab", s.V], ["最長位置", s.maxPos], ["共用 embedding", yes(s.tie)]]],
      ["序列混合", [["Attention", `${attnKind(s.nh, s.nkv)} · ${s.nh} Q / ${s.nkv} KV · head_dim ${s.hd}`], ["輸出 gate", actName(s.outGate)],
        s.qsa && ["QSA indexer", `${s.qsa.nh} heads × ${s.qsa.hd} · 每個 query 選 ${s.qsa.budget} 個 token · 壓縮 ${s.qsa.ratio}×`],
        ["Gated DeltaNet", `${s.lin.nk} K / ${s.lin.nv} V heads · ${s.lin.dk}/${s.lin.dv} 維 · conv ${s.lin.conv}`],
        ["RoPE", `θ = ${s.ropeTheta}${s.ropeType ? ` · ${s.ropeType}` : ""} · 旋轉前 ${s.rotaryDim} 維`]]],
      ["FFN", [...ffn, ["激活", actName(s.act)]]],
      ["其他", [["Norm", `zero-centered RMSNorm（× (1 + w)）· ε = ${fmtEps(s.eps)}`],
        s.ple.length && ["N-gram embedding", `第 ${s.ple.join("、")} 層 · ${s.ngram}-gram · ${s.pleDim} 維`], s.mtp && ["MTP", `${s.mtp} 層（speculative decoding）`]]]];
  },
};
