/* 騰訊 HY4 的視覺編碼器：任意解析度 ViT（learned 位置 + 2D RoPE），再用 2×2 卷積合併 patch、投影到語言模型 */
import { grp, op, res } from "../../lib/graph/ir.js";
import { attnGrp, lin, mlp2, normGrp } from "../../lib/graph/blocks.js";

export default {
  id: "hyv4-vision",
  match: vc => /^hy_v4/.test(vc.model_type || ""),
  spec(c, cfg, s) {
    const p = c.patch_size, merge = c.spatial_merge_size ?? 2;
    return { name: "HY4 ViT", D: c.hidden_size, I: c.intermediate_size, nh: c.num_attention_heads, hd: c.hidden_size / c.num_attention_heads,
      depth: c.num_hidden_layers, act: c.hidden_act, eps: c.rms_norm_eps ?? 1e-5, p, merge,
      pos: (c.max_image_size / p) ** 2 + 1, ropeTheta: c.rope_2d_theta ?? 10000, out: c.out_hidden_size ?? s.H };
  },
  build(s) {
    const v = s.vis, D = v.D, x = ["I", "P", D], L = "vit.layers.{i}", wide = D * v.merge ** 2;
    const vs = { norm: "layer", eps: v.eps, nh: v.nh, nkv: v.nh, hd: v.hd, act: v.act, ropeTheta: v.ropeTheta, ropeSub: `2D RoPE（高、寬）· θ = ${v.ropeTheta}` };
    const merged = ["I", "P/4", wide], out = ["I", "P/4", v.out];
    return [
      op("pixel_values", { kind: "io", shape: ["I", 3, "h", "w"], sub: "任意解析度，長邊最多 2048" }),
      op("Patch Embedding (Conv2d)", { kind: "mm", shape: x, sub: `${v.p}×${v.p} patch · 3 → ${D}`,
        w: [["vit.embeddings.patch_embedding.weight", [D, 3, v.p, v.p]], ["vit.embeddings.patch_embedding.bias", [D]]] }),
      op("+ Position Embedding", { kind: "rope", shape: x, sub: "learned，依圖片大小插值",
        w: [["vit.embeddings.position_embedding.weight", [v.pos, D]]] }),
      grp("Vision Layer", { kind: "layer", shape: x, repeat: v.depth, rvar: "i" }, [
        res(normGrp(vs, "LayerNorm", L + ".input_layernorm", x),
          attnGrp(vs, x, { P: L + ".self_attn", names: { q: "q_proj", k: "k_proj", v: "v_proj", o: "o_proj" }, rope: true, bias: { qkv: true, o: true } })),
        res(normGrp(vs, "LayerNorm", L + ".post_attention_layernorm", x),
          mlp2(vs, x, { up: "dense_h_to_4h", down: "dense_4h_to_h", P: L + ".mlp", I: v.I })),
      ]),
      normGrp({ norm: "rms", eps: v.eps }, "RMSNorm", "vit.perceive.norm", x),
      op("2×2 Conv：合併相鄰 patch", { kind: "mm", shape: merged, sub: `${D} → ${wide}`,
        w: [["vit.perceive.proj.0.weight", [wide, D, v.merge, v.merge]], ["vit.perceive.proj.0.bias", [wide]]] }),
      op("GELU", { kind: "ew", shape: merged }),
      op("1×1 Conv", { kind: "mm", shape: out, sub: `${wide} → ${v.out}`,
        w: [["vit.perceive.proj.2.weight", [v.out, wide, 1, 1]], ["vit.perceive.proj.2.bias", [v.out]]] }),
      op("每列結尾加 image_newline", { kind: "emb", shape: out, w: [["vit.perceive.image_newline", [v.out]]] }),
    ];
  },
};
