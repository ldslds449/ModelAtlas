/* Molmo3：ViT 取兩層的特徵接起來，用 attention pooling 把每 3×3 個 patch 併成 1 個 token，再用 SwiGLU 投影到語言模型 */
import { op, grp, res } from "../../lib/graph/ir.js";
import { attnGrp, gatedMlp, lin, mlp2 } from "../../lib/graph/blocks.js";
import { ln } from "./siglip.js";

export default {
  id: "molmo3-vision",
  match: vc => vc.model_type === "molmo3_vision",
  spec(vc, cfg) {
    const a = cfg.adapter_config, S = [vc.image_size].flat()[0];
    return { name: "Molmo3 ViT", D: vc.hidden_size, I: vc.intermediate_size, depth: vc.num_hidden_layers, nh: vc.num_attention_heads, nkv: vc.num_key_value_heads, hd: vc.head_dim,
      act: vc.hidden_act, norm: "layer", eps: vc.layer_norm_eps, size: S, patch: vc.patch_size, positions: vc.num_position_embeddings, patchIn: 3 * vc.patch_size ** 2,
      features: a.vision_feature_layer, pool: a.num_pooling_positions, poolH: a.hidden_size, poolHeads: a.num_attention_heads, projI: a.intermediate_size };
  },
  build(s) {
    const v = s.vis, p = "model.vit", l = p + ".transformer.resblocks.{i}", x = ["I", "P", v.D], F = v.features.length * v.D, c = "model.connector";
    const Pm = `P/${v.pool}`, y = ["I", Pm, v.pool, F], z = ["I", Pm, v.poolH], out = ["I", Pm, s.H], side = Math.sqrt(v.pool);
    return [
      op("pixel_values", { kind: "io", shape: ["I", "P", v.patchIn], sub: `${v.size}×${v.size} 的影像切塊，每塊 ${v.positions} 個 patch` }),
      lin("patch_embedding", p + ".patch_embedding", v.patchIn, v.D, ["I", "P", v.patchIn], true),
      op("+ Position Embedding", { kind: "rope", shape: x, sub: "learned", w: [[p + ".positional_embedding", [v.positions, v.D]]] }),
      grp("Vision Layer", { kind: "layer", shape: x, repeat: v.depth, rvar: "i" }, [
        res(ln("LayerNorm", l + ".attention_norm", x, v.eps), attnGrp(v, x, { P: l + ".attention", names: { q: "wq", k: "wk", v: "wv", o: "wo" }, bias: { qkv: true, o: true },
          title: "Vision Attention", mask: ["不加 mask", "同一塊的 patch 互相看得到"] })),
        res(ln("LayerNorm", l + ".ffn_norm", x, v.eps), mlp2(v, x, { P: l + ".feed_forward", up: "w1", down: "w2", I: v.I })),
      ]),
      op(`取第 ${v.features.join("、")} 層的輸出接起來`, { kind: "sh", shape: ["I", "P", F], sub: `${v.D} × ${v.features.length}` }),
      grp("Attention Pooling", { kind: "attn", shape: z, sub: `每 ${side}×${side} 個 patch → 1 個 token` }, [
        op("分組 + 組內位置嵌入", { kind: "emb", shape: y, w: [[c + ".positional_embeddings.bias", [v.pool, F]]] }),
        lin("wq（組內平均當 query）", c + ".image_pooling_2d.wq", F, v.poolH, ["I", Pm, 1, F], true),
        lin("wk", c + ".image_pooling_2d.wk", F, v.poolH, y, true), lin("wv", c + ".image_pooling_2d.wv", F, v.poolH, y, true),
        op("softmax(Q · Kᵀ) · V", { kind: "mm", shape: z, sub: `${v.poolHeads} heads` }),
      ]),
      gatedMlp({ act: "silu", mlpBias: false }, z, c + ".image_projector", v.projI, { gate: "w1", up: "w3", down: "w2" }, "Image Projector", { out: s.H }),
      op("影像 token", { kind: "io", shape: out, sub: `每 ${v.pool} 個 patch 1 個 token` }),
    ];
  },
};
