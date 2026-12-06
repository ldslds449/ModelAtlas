import { op } from "../../lib/graph/ir.js";
import { lin, normGrp } from "../../lib/graph/blocks.js";

function project(s, shape, path) {
  return [
    op("RMSNorm（無權重）", { kind: "norm", shape }),
    lin("embedding_projection", path + ".embedding_projection", shape.at(-1), s.H, shape, false),
  ];
}

export default {
  id: "gemma-unified",
  match: vc => vc.model_type === "gemma4_unified_vision",
  spec(vc, cfg) {
    return { name: "直接投影影像 patch", patch: 3 * vc.model_patch_size ** 2, H: vc.mm_embed_dim, positions: vc.mm_posemb_size,
      audio: cfg.audio_config?.output_proj_dims };
  },
  build(s) {
    const { patch, H: hidden, positions } = s.vis;
    const x = ["B", "P", patch], projected = ["B", "P", hidden];
    const norm = { norm: "layer", eps: 1e-5 }, path = "model.vision_embedder";
    return [
      op("pixel_values", { kind: "io", shape: x, sub: "攤平合併後的影像 patch" }),
      normGrp(norm, "Patch LayerNorm", path + ".patch_ln1", x),
      lin("patch_dense", path + ".patch_dense", patch, hidden, x, true),
      normGrp(norm, "Patch LayerNorm", path + ".patch_ln2", projected),
      op("+ 2D Position Embedding", { kind: "emb", shape: projected,
        w: [[path + ".pos_embedding", [positions, 2, hidden]]] }),
      normGrp(norm, "Position LayerNorm", path + ".pos_norm", projected),
      ...project(s, projected, "model.embed_vision"),
    ];
  },
  audio(s) {
    const shape = ["B", "A", s.vis.audio];
    return [op("input_features", { kind: "io", shape, sub: "分段後的音訊波形" }),
      ...project(s, shape, "model.embed_audio")];
  },
};
