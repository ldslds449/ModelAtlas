/* Step-5 的視覺編碼器（Perception Encoder）：pre-LN ViT，每個分支輸出乘一個學得的 layer scale；最後用兩次 stride 2 的 Conv 把 token 數縮成 1/16 */
import { op, grp, res } from "../../lib/graph/ir.js";
import { attnGrp, lin, mlp2 } from "../../lib/graph/blocks.js";
import { ln } from "./siglip.js";

export default {
  id: "perception-encoder",
  match: vc => vc.model_type === "perception_encoder",
  spec(vc, cfg, s) {
    const D = vc.width, I = vc.intermediate_size ?? Math.round(D * 35 / 6);
    if (!vc.intermediate_size) s.warnings.push(`vision_config 沒有 intermediate_size，依 checkpoint 以 ${I} 畫。`);
    return { name: "Perception Encoder", D, I, depth: vc.layers, nh: vc.heads, nkv: vc.heads, hd: D / vc.heads, act: vc.hidden_act, norm: "layer", eps: 1e-5,
      size: vc.image_size, patch: vc.patch_size, ls: vc.ls_init_value != null, grid: vc.image_size / vc.patch_size, projBias: cfg.projector_bias };
  },
  build(s) {
    const v = s.vis, n = v.grid ** 2, x = ["I", n, v.D], p = "vision_model", l = p + ".transformer.resblocks.{i}";
    const scale = (name, shape) => v.ls && op("× layer scale", { kind: "ew", shape, sub: "逐通道", w: [[`${l}.${name}.gamma`, [v.D]]] });
    const down = (i, a, b) => op("Conv2d 3×3（stride 2）", { kind: "mm", shape: ["I", b, v.grid / 2 ** i, v.grid / 2 ** i], sub: `${a} → ${b}`,
      w: [[`${p}.vit_downsampler${i}.weight`, [b, a, 3, 3]], [`${p}.vit_downsampler${i}.bias`, [b]]] });
    const out = (v.grid / 4) ** 2, z = ["I", out, 4 * v.D];
    return [
      op("pixel_values", { kind: "io", shape: ["I", 3, v.size, v.size] }),
      op("Patch Embedding (Conv2d)", { kind: "mm", shape: x, sub: `${v.patch}×${v.patch} patch`, w: [[p + ".conv1.weight", [v.D, 3, v.patch, v.patch]]] }),
      op("+ Position Embedding", { kind: "rope", shape: x, sub: "learned", w: [[p + ".positional_embedding", [n, v.D]]] }),
      ln("LayerNorm (pre)", p + ".ln_pre", x, v.eps),
      grp("Vision Layer", { kind: "layer", shape: x, repeat: v.depth, rvar: "i" }, [
        res(ln("LayerNorm", l + ".ln_1", x, v.eps), vAttn(v, x, l + ".attn"), scale("ls_1", x)),
        res(ln("LayerNorm", l + ".ln_2", x, v.eps), mlp2(v, x, { P: l + ".mlp", up: "c_fc", down: "c_proj", I: v.I }), scale("ls_2", x)),
      ]),
      down(1, v.D, 2 * v.D), down(2, 2 * v.D, 4 * v.D), op("攤平", { kind: "sh", shape: z }),
      lin("vit_large_projector", "vit_large_projector", 4 * v.D, s.H, z, v.projBias),
      op("影像 token", { kind: "io", shape: ["I", out, s.H], sub: `每張圖 ${out} 個 token` }),
    ];
  },
};
/* PyTorch nn.MultiheadAttention 的命名：in_proj_weight / in_proj_bias */
function vAttn(v, x, p) {
  const g = attnGrp(v, x, { P: p, names: { q: "q", k: "k", v: "v", o: "out_proj" }, fused: "in_proj", bias: { qkv: true, o: true }, rope: true, title: "Vision Attention",
    mask: ["不加 mask", "整張圖的 patch 互相看得到"] });
  g.c[0].w = g.c[0].w.map(([n, sh]) => [n.replace("in_proj.", "in_proj_"), sh]);
  return g;
}
