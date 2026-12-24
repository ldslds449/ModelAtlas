/* 共用：SigLIP 式的 ViT（pre-LN、learned 位置、fc1 / fc2），給 projector 各不相同的多模態模型用 */
import { op, grp, res } from "../../lib/graph/ir.js";
import { attnGrp, lin, mlp2, normGrp } from "../../lib/graph/blocks.js";

export const ln = (label, path, shape, eps = 1e-6) => normGrp({ norm: "layer", eps }, label, path, shape);

/** vision_config → 畫 SigLIP ViT 需要的欄位 */
export const siglipSpec = vc => ({
  D: vc.hidden_size, H: vc.hidden_size, I: vc.intermediate_size, depth: vc.num_hidden_layers, nh: vc.num_attention_heads, nkv: vc.num_attention_heads,
  hd: vc.hidden_size / vc.num_attention_heads, act: vc.hidden_act, norm: "layer", eps: vc.layer_norm_eps ?? 1e-6,
  patch: vc.patch_size, channels: vc.num_channels ?? 3, positions: (vc.image_size / vc.patch_size) ** 2,
});

/** 影像 → patch → 位置嵌入 */
export const siglipEmbed = (v, p, x) => [
  op("pixel_values", { kind: "io", shape: ["I", v.channels, "高", "寬"] }),
  op("Patch Embedding (Conv2d)", { kind: "mm", shape: x, sub: `${v.patch}×${v.patch} patch · ${v.channels} → ${v.D}`,
    w: [[p + ".embeddings.patch_embedding.weight", [v.D, v.channels, v.patch, v.patch]], [p + ".embeddings.patch_embedding.bias", [v.D]]] }),
  op("+ Position Embedding", { kind: "rope", shape: x, sub: `learned ${Math.sqrt(v.positions)}×${Math.sqrt(v.positions)} 網格，依影像大小內插`,
    w: [[p + ".embeddings.position_embedding.weight", [v.positions, v.D]]] }),
];

/** count 層 encoder；start 是第一層的層號 */
export const siglipLayers = (v, p, x, { start = 0, count = v.depth, rope = false } = {}) => {
  const l = `${p}.encoder.layers.${start ? `{L${start}+i}` : "{i}"}`;
  return grp("Vision Layer", { kind: "layer", shape: x, repeat: count, rvar: "i", sub: count === v.depth ? "" : `第 ${start + 1}～${start + count} 層` }, [
    res(ln("LayerNorm", l + ".layer_norm1", x, v.eps),
      attnGrp({ ...v, ropeSub: "依 patch 的高、寬旋轉" }, x, { P: l + ".self_attn", names: { q: "q_proj", k: "k_proj", v: "v_proj", o: "out_proj" },
        bias: { qkv: true, o: true }, rope, title: "Vision Attention", mask: ["不加 mask", "同一張圖的 patch 互相看得到"] })),
    res(ln("LayerNorm", l + ".layer_norm2", x, v.eps), mlp2(v, x, { P: l + ".mlp", up: "fc1", down: "fc2", I: v.I })),
  ]);
};
