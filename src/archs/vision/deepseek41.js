import { grp, op, res } from "../../lib/graph/ir.js";
import { attnGrp, lin, normGrp } from "../../lib/graph/blocks.js";

export default {
  id: "deepseek41-vision",
  match: vc => vc.model_type === "deepseek_v41_vision",
  spec(c, cfg, s) {
    return { name: "DeepSeek Vision Transformer", H: c.hidden_size, I: c.intermediate_size, nh: c.num_attention_heads, nkv: c.num_attention_heads,
      hd: c.hidden_size / c.num_attention_heads, norm: "rms", eps: s.eps, ropeTheta: c.rope_theta,
      depth: c.num_hidden_layers, patch: c.patch_size, merge: c.downsample_ratio };
  },
  build(s) {
    const v = s.vis, x = ["I", "P", v.H], p = "vision.blocks.{i}", width = v.H * v.merge ** 2;
    const pixels = 3 * v.patch ** 2, out = ["I", "P′", s.H];
    return [
      op("pixel_values", { kind: "io", shape: ["I", "P", pixels] }),
      lin("patch_embed", "vision.patch_embed.proj", pixels, v.H, ["I", "P", pixels], true),
      grp("Vision Layer", { kind: "layer", shape: x, repeat: v.depth, rvar: "i" }, [
        res(normGrp(v, "RMSNorm", p + ".norm1", x),
          attnGrp({ ...v, ropeSub: "影像高度與寬度的 2D RoPE" }, x, { P: p + ".attn", names: { o: "wo" },
            fused: "wqkv", rope: true, bias: { qkv: true, o: true } })),
        res(normGrp(v, "RMSNorm", p + ".norm2", x), grp("MLP", { kind: "mlp", shape: x }, [
          lin("w1", p + ".mlp.w1", v.H, 2 * v.I, x, false),
          op("SwiGLU", { kind: "ew", shape: ["I", "P", v.I] }),
          lin("w2", p + ".mlp.w2", v.I, v.H, ["I", "P", v.I], false),
        ])),
      ]),
      normGrp(v, "Final RMSNorm", "vision.norm", x),
      op("合併相鄰 patch", { kind: "sh", shape: ["I", "P′", width] }),
      lin("w1", "aligner.w1", width, s.H, ["I", "P′", width], true),
      op("GELU", { kind: "ew", shape: out }),
      lin("w2", "aligner.w2", s.H, s.H, out, true),
      op("加入影像邊界及換行向量", { kind: "emb", shape: out,
        w: ["image_start", "image_end", "image_newline"].map(name => [name, [s.H]]) }),
    ];
  },
};
