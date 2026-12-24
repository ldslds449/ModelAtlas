import { grp, op, res } from "../../lib/graph/ir.js";
import { actName, attnGrp, gatedMlp, lin, normGrp } from "../../lib/graph/blocks.js";
import { mistral3NewNames } from "./shared.js";

export default {
  id: "pixtral",
  match: vc => vc.model_type === "pixtral",
  spec(vc, cfg, s) {
    return { name: "Pixtral", H: vc.hidden_size, I: vc.intermediate_size, nh: vc.num_attention_heads,
      nkv: vc.num_attention_heads, hd: vc.head_dim, depth: vc.num_hidden_layers,
      eps: s.eps, norm: "rms", act: vc.hidden_act, ropeTheta: vc.rope_parameters?.rope_theta ?? vc.rope_theta,
      ropeSub: "依影像的高度和寬度旋轉", patch: vc.patch_size, channels: vc.num_channels,
      merge: cfg.spatial_merge_size, projBias: cfg.multimodal_projector_bias, projAct: cfg.projector_hidden_act,
      stem: cfg.model_type === "mistral_large4" || cfg.model_type === "nemochonk" || mistral3NewNames(cfg) ? "model." : "" };
  },
  build(s) {
    const v = s.vis, p = v.stem + "vision_tower", l = p + ".transformer.layers.{i}";
    const x = ["I", "P", v.H], merged = ["I", "P′", v.H], out = ["I", "P′", s.H];
    const proj = v.stem + "multi_modal_projector", width = v.H * v.merge ** 2;
    return [
      op("pixel_values", { kind: "io", shape: ["I", v.channels, "高", "寬"] }),
      op("Patch Embedding (Conv2d)", { kind: "emb", shape: x,
        w: [[p + ".patch_conv.weight", [v.H, v.channels, v.patch, v.patch]]] }),
      normGrp(v, "RMSNorm", p + ".ln_pre", x),
      grp("Pixtral Encoder Layer", { kind: "layer", shape: x, repeat: v.depth, rvar: "i" }, [
        res(normGrp(v, "RMSNorm", l + ".attention_norm", x),
          attnGrp(v, x, { P: l + ".attention", names: { q: "q_proj", k: "k_proj", v: "v_proj", o: "o_proj" },
            bias: {}, rope: true, mask: ["+ image mask", "只看同一張圖的 patch"] })),
        res(normGrp(v, "RMSNorm", l + ".ffn_norm", x), gatedMlp(v, x, l + ".feed_forward", v.I)),
      ]),
      normGrp(v, "RMSNorm", proj + ".norm", x),
      op("合併相鄰 patch", { kind: "sh", shape: ["I", "P′", width] }),
      lin("merging_layer", proj + ".patch_merger.merging_layer", width, v.H, ["I", "P′", width], false),
      lin("linear_1", proj + ".linear_1", v.H, s.H, merged, v.projBias),
      op(actName(v.projAct), { kind: "ew", shape: out }),
      lin("linear_2", proj + ".linear_2", s.H, s.H, out, v.projBias),
    ];
  },
};
