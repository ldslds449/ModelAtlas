/* Qwen-VL 系列的視覺編碼器（qwen2_vl、qwen2_5_vl、qwen3_vl、qwen4）：動態解析度，patch 攤平成一串，最後每 2×2 patch 合併成 1 個 token */
import { op, grp, res } from "../../lib/graph/ir.js";
import { lin, normGrp, attnGrp, gatedMlp, actName, layerStack } from "../../lib/graph/blocks.js";

export default {
  id: "qwen-vl",
  match: vc => !!(vc.spatial_merge_size && vc.temporal_patch_size),
  spec(vc, cfg, s, mt) {
    const H = s.H;
    const variant = mt==="qwen2_vl" ? "v2" : mt==="qwen2_5_vl" ? "v25" : "v3";
    const D = variant==="v2" ? (vc.embed_dim??1280) : vc.hidden_size;
    const v = {kind:"qwen", variant, D, depth:vc.depth, nh:vc.num_heads, hd:D/vc.num_heads,
      I: variant==="v2" ? D*(vc.mlp_ratio??4) : vc.intermediate_size,
      out: variant==="v2" ? (vc.hidden_size??H) : (vc.out_hidden_size??H),
      p:vc.patch_size, tp:vc.temporal_patch_size, ms:vc.spatial_merge_size, C:vc.in_channels??vc.in_chans??3,
      act: vc.hidden_act ?? (variant==="v2"?"quick_gelu":"silu"), norm: variant==="v25"?"rms":"layer", eps:1e-6,
      posEmb: variant==="v3" ? (vc.num_position_embeddings??0) : 0,
      window: variant==="v25" ? vc.window_size : null, fullatt: vc.fullatt_block_indexes||[],
      deepstack: /^qwen3_vl/.test(mt) ? (vc.deepstack_visual_indexes||[]) : [],
      prefix: variant==="v3" ? "model.visual." : "visual.",
      name: {v2:"Qwen2-VL ViT",v25:"Qwen2.5-VL ViT",v3:/^qwen4/.test(mt)?"Qwen4 ViT":/^qwen3_5/.test(mt)?"Qwen3.5 ViT":"Qwen3-VL ViT"}[variant]};
    s.lmPrefix = variant==="v3" ? "model.language_model." : null;
    return v;
  },
  build(s) {

  const v=s.vis, pre=v.prefix, D=v.D;
  const vs = {norm:v.norm, eps:v.eps, gemma:false, nh:v.nh, nkv:v.nh, hd:v.hd, qkNorm:false, act:v.act, mlpBias:true, fused:false,
    ropeTheta:10000, ropeSub:`2D：高、寬各佔一半維度`};
  const normName = v.norm==="rms" ? "RMSNorm" : "LayerNorm";
    const P="P", x=[1,P,D], m4=v.ms*v.ms, Pm=`P/${m4}`, I3=[1,P,v.I];
    const block = (type, start, count, index) => {
    const Bk = pre + "blocks." + index;
    const mlp = v.variant==="v25" ? gatedMlp(vs,x,Bk+".mlp",v.I)
      : grp("MLP",{kind:"mlp",shape:x,sub:`${D} → ${v.I} → ${D} · ${actName(v.act)}`},[
          lin(v.variant==="v2"?"fc1":"linear_fc1",Bk+".mlp."+(v.variant==="v2"?"fc1":"linear_fc1"),D,v.I,x,true), op(actName(v.act),{kind:"ew",shape:I3}),
          lin(v.variant==="v2"?"fc2":"linear_fc2",Bk+".mlp."+(v.variant==="v2"?"fc2":"linear_fc2"),v.I,D,I3,true)]);
    const attn = attnGrp(vs,x,{P:Bk+".attn",names:{q:"q",k:"k",v:"v",o:"proj"},rope:true,causal:false,bias:{qkv:true,o:true},fused:"qkv",title:"Vision Attention",
      mask: type === "window" ? ["+ window mask",`同一個 ${v.window}px window 內雙向`] : ["不加 mask","同一張圖的 patch 互相看得到"]});
    return grp("Vision Block",{kind:"layer",shape:x,repeat:count,rvar:"i",sub:type === "window" ? "局部視窗" : "全域注意力"},[
      res(normGrp(vs,normName,Bk+".norm1",x),attn), res(normGrp(vs,normName,Bk+".norm2",x),mlp)]);
    };
    const blocks = v.window
      ? layerStack(Array.from({length:v.depth}, (_, i) => v.fullatt.includes(i) ? "full" : "window"), block, { x, prefix: pre+"blocks" })
      : block("full", 0, v.depth, "{i}");
    const ds = v.deepstack.length;
    const merger = (path,label,postNorm) => grp(label,{kind:"emb",shape:[1,Pm,v.out],sub:`每 ${v.ms}×${v.ms} 個 patch 合併 → ${v.out}`},[
      !postNorm && normGrp(vs,normName,path+(v.variant==="v3"?".norm":".ln_q"),x),
      op(`每 ${v.ms}×${v.ms} 個相鄰 patch 接起來`,{kind:"sh",shape:[1,Pm,m4*D],sub:`${D} × ${m4} = ${m4*D}`}),
      postNorm && normGrp(vs,normName,path+".norm",[1,Pm,m4*D]),
      lin(v.variant==="v3"?"linear_fc1":"mlp.0",path+(v.variant==="v3"?".linear_fc1":".mlp.0"),m4*D,m4*D,[1,Pm,m4*D],true),
      op("GELU",{kind:"ew",shape:[1,Pm,m4*D]}),
      lin(v.variant==="v3"?"linear_fc2":"mlp.2",path+(v.variant==="v3"?".linear_fc2":".mlp.2"),m4*D,v.out,[1,Pm,m4*D],true)]);
    return [
      op("pixel_values",{kind:"io",shape:[P,v.C*v.tp*v.p*v.p],sub:`圖切成 ${v.p}×${v.p} 的 patch（每 ${v.tp} 幀一組），P = patch 數，隨解析度變動`}),
      op("Patch Embed (Conv3d)",{kind:"mm",shape:[P,D],sub:`kernel ${v.tp}×${v.p}×${v.p} · ${v.C} → ${D}`,
        w:[[pre+"patch_embed.proj.weight",[D,v.C,v.tp,v.p,v.p]], v.variant==="v3" && [pre+"patch_embed.proj.bias",[D]]].filter(Boolean)}),
      v.posEmb && op("+ 位置 embedding",{kind:"rope",shape:[P,D],sub:`learned ${Math.sqrt(v.posEmb)}×${Math.sqrt(v.posEmb)} 網格，雙線性內插到圖的大小`,w:[[pre+"pos_embed.weight",[v.posEmb,D]]]}),
      v.window && op("依 window 重新排列 patch",{kind:"sh",shape:[P,D],sub:`window ${v.window} px`}),
      blocks,
      ds && grp(`DeepStack × ${ds}`,{kind:"emb",shape:[1,Pm,v.out],sub:`第 ${v.deepstack.join("、")} 層的輸出各自合併，加到語言模型前 ${ds} 層的 hidden state`},[
        grp("DeepStack Merger",{kind:"emb",shape:[1,Pm,v.out],repeat:ds,rvar:"k",to:[`語言模型第 ${Array.from({length:ds},(_,i)=>i).join("、")} 層的 hidden state`]},[merger(pre+"deepstack_merger_list.{k}","Patch Merger",true).c])]),
      merger(pre+"merger","Patch Merger",false),
      op("影像 token",{kind:"io",shape:[Pm,v.out],sub:`每張圖 P/${m4} 個 token`})];
  },
};
