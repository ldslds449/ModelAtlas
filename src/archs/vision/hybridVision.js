import { grp, op, res } from "../../lib/graph/ir.js";
import { attnGrp, gatedMlp, lin, mlp2, normGrp } from "../../lib/graph/blocks.js";

export default {
  id: "hybrid-vision",
  match: (vc, cfg) => ["glm5_next_vision", "glm_loop_vision", "glm_ocr_vision"].includes(vc.model_type) || ["kimi_k25", "kimi_k3", "kimi_k31"].includes(cfg.model_type),
  spec(c, cfg) {
    const k25 = cfg.model_type === "kimi_k25", kimi = k25 || ["kimi_k3", "kimi_k31"].includes(cfg.model_type), H = c.vt_hidden_size ?? c.hidden_size;
    const nh = c.vt_num_attention_heads ?? c.num_heads;
    return { name: kimi ? "MoonViT" : "GLM Vision Transformer", kimi, k25, H, I: c.vt_intermediate_size ?? c.intermediate_size, nh, nkv: nh,
      hd: (c.qkv_hidden_size ?? H) / nh, depth: c.vt_num_hidden_layers ?? c.depth,
      eps: c.rms_norm_eps ?? c.projector_ln_eps, norm: k25 ? "layer" : "rms", act: c.activation_func ?? c.hidden_act ?? "gelu",
      patch: c.patch_size, temporal: c.temporal_patch_size, channels: c.in_channels ?? 3,
      mlpBias: !kimi || k25, bias: c.attn_bias ?? c.attention_bias ?? k25,
      merge: c.merge_kernel_size ?? [c.spatial_merge_size, c.spatial_merge_size],
      pos: [c.init_pos_emb_height, c.init_pos_emb_width], projI: c.projection_intermediate_size ?? c.out_hidden_size * (c.in_channels ?? 3) };   // GLM-OCR 沒寫：實作用 out_hidden_size × in_channels
  },
  build(s) {
    const v = s.vis, x = ["I", "P", v.H], out = ["I", "P′", s.H];
    const p = v.kimi ? "vision_tower" : "model.visual";
    const l = p + (v.kimi ? ".encoder.blocks.{i}" : ".blocks.{i}");
    const kernel = v.kimi ? [v.H, v.channels, v.patch, v.patch] : [v.H, v.channels, v.temporal, v.patch, v.patch];
    const merged = ["I", "P′", v.H * v.merge[0] * v.merge[1]];
    const norm = v.k25 ? "LayerNorm" : "RMSNorm";
    return [
      op("pixel_values", { kind: "io", shape: ["I", v.channels, "影格", "高", "寬"] }),
      op("Patch Embedding", { kind: "emb", shape: x,
        w: [[p + ".patch_embed.proj.weight", kernel], ...(!v.kimi || v.k25 ? [[p + ".patch_embed.proj.bias", [v.H]]] : [])] }),
      v.kimi && op("+ 插值後的位置嵌入", { kind: "emb", shape: x,
        w: [[p + ".patch_embed.pos_emb.weight", [...v.pos, v.H]]] }),
      grp("Vision Layer", { kind: "layer", shape: x, repeat: v.depth, rvar: "i" }, [
        res(normGrp(v, norm, l + (v.kimi ? ".norm0" : ".norm1"), x),
          attnGrp({ ...v, qkNorm: !v.kimi, ropeSub: "視覺位置 RoPE" }, x, {
            P: v.kimi ? l : l + ".attn", names: { o: v.kimi ? "wo" : "proj" },
            fused: v.kimi ? "wqkv" : "qkv", bias: { qkv: v.bias, o: v.bias }, rope: true,
            mask: ["+ image mask", "依影像與影格的邊界區分 patch"],
          })),
        res(normGrp(v, norm, l + (v.kimi ? ".norm1" : ".norm2"), x),
          v.kimi ? mlp2(v, x, { P: l + ".mlp", up: "fc0", down: "fc1", I: v.I, bias: v.k25 })
            : gatedMlp(v, x, l + ".mlp", v.I)),
      ]),
      normGrp(v, "Final " + norm, p + (v.kimi ? ".encoder.final_layernorm" : ".post_layernorm"), x),
      ...(v.kimi ? [
        op("空間 patch 合併與時間平均", { kind: "sh", shape: v.k25 ? ["I", "P′", v.merge[0] * v.merge[1], v.H] : merged }),
        v.k25 && normGrp(v, norm, "mm_projector.pre_norm", ["I", "P′", v.merge[0] * v.merge[1], v.H]),
        v.k25 && op("合併通道維度", { kind: "sh", shape: merged }),
        lin("proj.0", "mm_projector.proj.0", merged[2], merged[2], merged, v.k25),
        op("GELU", { kind: "ew", shape: merged }),
        lin("proj.2", "mm_projector.proj.2", merged[2], s.H, merged, v.k25),
        !v.k25 && normGrp(v, "RMSNorm", "mm_projector.post_norm", out),
      ] : [
        op("Spatial Downsample (Conv2d)", { kind: "mm", shape: out,
          w: [[p + ".downsample.weight", [s.H, v.H, ...v.merge]], [p + ".downsample.bias", [s.H]]] }),
        lin("proj", p + ".merger.proj", s.H, s.H, out, false),
        normGrp({ norm: "layer", eps: v.eps }, "LayerNorm", p + ".merger.post_projection_norm", out),
        gatedMlp({ ...v, mlpBias: false }, out, p + ".merger", v.projI),
      ]),
    ];
  },
};
