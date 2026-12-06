/* 固定解析度的 ViT（CLIP、SigLIP），接 LLaVA 或 Gemma 3 的 projector */
import { op, grp, res } from "../../lib/graph/ir.js";
import { lin, normGrp, attnGrp, actName } from "../../lib/graph/blocks.js";
import { LM_PREFIX } from "./shared.js";

export default {
  id: "vit",
  match: vc => !["llama4_vision_model", "pixtral"].includes(vc.model_type) && !!(vc.image_size && vc.patch_size && vc.hidden_size),
  spec(vc, cfg, s, mt) {
    const H = s.H, vmt = String(vc.model_type || "");
    const clip = /clip/.test(vmt), S=vc.image_size, p=vc.patch_size, N=(S/p)**2;
    const proj = /llava/.test(mt) ? "llava" : mt==="gemma3" ? "gemma3" : null;
    const fl = cfg.vision_feature_layer ?? -2;
    const v = {kind:"vit", clip, D:vc.hidden_size, depth:vc.num_hidden_layers, nh:vc.num_attention_heads, hd:vc.hidden_size/vc.num_attention_heads,
      I:vc.intermediate_size, act:vc.hidden_act, norm:"layer", eps:vc.layer_norm_eps??1e-5, S, p, N, C:vc.num_channels??3,
      head: !clip && vc.vision_use_head, proj, featLayer: Array.isArray(fl)?fl:[fl], select: cfg.vision_feature_select_strategy??"default",
      projAct: cfg.projector_hidden_act??"gelu", mmTokens: cfg.mm_tokens_per_image??256, out:H,
      prefix:"vision_tower.vision_model.", name: clip?"CLIP ViT":/siglip/.test(vmt)?"SigLIP ViT":"ViT"};
    if (!proj) s.warnings.push(`沒有「${mt}」的 projector 模板，圖上只畫視覺編碼器，projector 的權重請看「權重 Tensors」分頁。`);
    if (v.head) s.warnings.push("SigLIP 的 attention pooling head 沒有畫出。");
    s.lmPrefix = LM_PREFIX[mt] || null;
    return v;
  },
  build(s) {

  const v=s.vis, pre=v.prefix, D=v.D;
  const vs = {norm:v.norm, eps:v.eps, gemma:false, nh:v.nh, nkv:v.nh, hd:v.hd, qkNorm:false, act:v.act, mlpBias:true, fused:false,
    ropeTheta:10000, ropeSub:`2D：高、寬各佔一半維度`};
  const normName = v.norm==="rms" ? "RMSNorm" : "LayerNorm";
  // ViT（CLIP / SigLIP）
  const n=v.N, T=n+(v.clip?1:0), x=["I",T,D], E=pre+"encoder.layers.{j}", I3=["I",T,v.I];
  const steps = [
    op("pixel_values",{kind:"io",shape:["I",v.C,v.S,v.S],sub:`固定 ${v.S}×${v.S}，I = 圖片數`}),
    op("Patch Embedding (Conv2d)",{kind:"mm",shape:["I",n,D],sub:`${v.p}×${v.p} patch · ${v.C} → ${D} · ${n} 個 patch`,
      w:[[pre+"embeddings.patch_embedding.weight",[D,v.C,v.p,v.p]], !v.clip && [pre+"embeddings.patch_embedding.bias",[D]]].filter(Boolean)}),
    v.clip && op("前面加 [CLS]",{kind:"sh",shape:x,w:[[pre+"embeddings.class_embedding",[D]]]}),
    op("+ Position Embedding",{kind:"rope",shape:x,sub:`learned · ${T} × ${D}`,w:[[pre+"embeddings.position_embedding.weight",[T,D]]]}),
    v.clip && normGrp(vs,"LayerNorm (pre)",pre+"pre_layrnorm",x),
    grp("Encoder Layer",{kind:"layer",shape:x,repeat:v.depth,rvar:"j"},[
      res(normGrp(vs,"LayerNorm",E+".layer_norm1",x),
        attnGrp(vs,x,{P:E+".self_attn",names:{q:"q_proj",k:"k_proj",v:"v_proj",o:"out_proj"},rope:false,causal:false,bias:{qkv:true,o:true},title:"Vision Attention",mask:["不加 mask","整張圖的 patch 互相看得到"]})),
      res(normGrp(vs,"LayerNorm",E+".layer_norm2",x),
        grp("MLP",{kind:"mlp",shape:x,sub:`${D} → ${v.I} → ${D} · ${actName(v.act)}`},[
          lin("fc1",E+".mlp.fc1",D,v.I,x,true), op(actName(v.act),{kind:"ew",shape:I3}), lin("fc2",E+".mlp.fc2",v.I,D,I3,true)]))]),
    normGrp(vs, v.proj==="llava" && !v.featLayer.includes(-1) ? "post_layernorm（LLaVA 用不到）" : "LayerNorm (post)", pre+"post_layernorm",x)];
  if (v.proj==="llava"){
    const k=v.featLayer.length, Dk=D*k, nOut = v.select==="full" ? T : n, y=["I",nOut,Dk];
    steps.push(
      op(`取第 ${v.featLayer.join("、")} 層的輸出${v.select==="full"?"":"，去掉 [CLS]"}`,{kind:"sh",shape:y,sub:k>1?"多層接起來":"不是最後一層"}),
      grp("Multi-modal Projector",{kind:"emb",shape:["I",nOut,s.H],sub:`${Dk} → ${s.H} → ${s.H} · ${actName(v.projAct)}`},[
        lin("linear_1","multi_modal_projector.linear_1",Dk,s.H,y,true), op(actName(v.projAct),{kind:"ew",shape:["I",nOut,s.H]}),
        lin("linear_2","multi_modal_projector.linear_2",s.H,s.H,["I",nOut,s.H],true)]),
      op("影像 token",{kind:"io",shape:["I",nOut,s.H],sub:`每張圖 ${nOut} 個 token`}));
  } else if (v.proj==="gemma3"){
    const side=Math.sqrt(n), t=Math.sqrt(v.mmTokens), y=["I",v.mmTokens,D];
    steps.push(grp("Multi-modal Projector",{kind:"emb",shape:["I",v.mmTokens,s.H],sub:`${n} patch → ${v.mmTokens} token → ${s.H}`},[
      op(`排回 ${side}×${side} 網格 → avg pool`,{kind:"sh",shape:y,sub:`${side}×${side} → ${t}×${t}`}),
      normGrp({norm:"rms",eps:v.eps,gemma:true},"RMSNorm","multi_modal_projector.mm_soft_emb_norm",y),
      op("× mm_input_projection",{kind:"mm",shape:["I",v.mmTokens,s.H],sub:`${D} → ${s.H}（沒有 bias）`,w:[["multi_modal_projector.mm_input_projection_weight",[D,s.H]]]})]),
      op("影像 token",{kind:"io",shape:["I",v.mmTokens,s.H],sub:`每張圖 ${v.mmTokens} 個 token`}));
  }
  return steps;
  },
};
