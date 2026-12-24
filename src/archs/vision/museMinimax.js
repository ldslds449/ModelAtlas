import { grp, op, res } from "../../lib/graph/ir.js";
import { attnGrp, layerStack, lin, mlp2, normGrp } from "../../lib/graph/blocks.js";

export default {
  id: "muse-minimax-vision",
  match: (vc, cfg) => vc.model_type === "muse_glimmer_vision" || cfg.model_type === "minimax_m3_vl",
  spec(c, cfg) {
    const muse = c.model_type === "muse_glimmer_vision", nh = c.num_attention_heads;
    return { name: muse ? "Muse Vision" : "MiniMax M3 Vision", muse, H: c.hidden_size, I: c.intermediate_size,
      depth: c.num_hidden_layers, nh, nkv: nh, hd: c.hidden_size / nh,
      patch: c.patch_size, temporal: c.patch_temporal ?? c.img_token_compression_config?.temporal_patch_size,
      merge: c.merge_size ?? c.img_token_compression_config?.spatial_merge_size,
      type: c.layer_types, window: c.pos_emb_height && c.pos_emb_height * c.patch_size,
      fullatt: c.layer_types?.flatMap((type, i) => type === "full_attention" ? [i] : []),
      ijPos: !!c.use_ij_pos_encoding, videoPool: Math.sqrt(c.video_compression_ratio ?? 1),   // Muse Glimmer 1.5 起
      positions: c.pos_emb_height * c.pos_emb_width, norm: "layer", eps: c.layer_norm_eps,
      projector: cfg.projector_hidden_size, ropeTheta: c.rope_parameters?.rope_theta ?? c.rope_theta,
      ropeSub: muse ? "影像座標 RoPE" : "時間、高度與寬度的 3D RoPE", act: c.hidden_act };
  },
  build(s) {
    const v = s.vis, p = v.muse ? "model.vision_tower" : "vision_tower.vision_model";
    const prefix = p + (v.muse ? ".layers" : ".encoder.layers");
    const x = ["I", "P", v.H], merged = ["I", "P′", s.H], pixels = 3 * v.temporal * v.patch ** 2;
    const layer = (kind, start, count, i) => {
      const l = prefix + "." + i;
      return grp("Vision Layer", { kind: "layer", shape: x, repeat: count, rvar: "i" }, [
        res(normGrp(v, "LayerNorm", l + (v.muse ? ".norm1" : ".layer_norm1"), x),
          attnGrp(v, x, { P: l + (v.muse ? ".attn" : ".self_attn"),
            names: { q: "q_proj", k: "k_proj", v: "v_proj", o: v.muse ? "proj" : "out_proj" },
            bias: { qkv: true, o: true }, rope: true,
            mask: kind === "window_attention" ? ["+ window mask", `視窗 ${v.window} px`] : null })),
        res(normGrp(v, "LayerNorm", l + (v.muse ? ".norm2" : ".layer_norm2"), x),
          mlp2(v, x, { P: l + ".mlp", up: "fc1", down: "fc2", I: v.I })),
      ]);
    };
    const adapter = (base, first, second, input, width, output, bias) => [
      lin(first, base + "." + first, input.at(-1), width, input, bias),
      op("GELU", { kind: "ew", shape: [...input.slice(0, -1), width] }),
      lin(second, base + "." + second, width, output, [...input.slice(0, -1), width], bias),
    ];
    const projected = ["I", "P", s.H], area = v.merge ** 2;
    return [
      op("pixel_values", { kind: "io", shape: ["I", "P", pixels] }),
      v.muse ? [
        lin("Patch Embedding", p + ".patch_embedder.patch_embedding", pixels, v.H, ["I", "P", pixels], false),
        op("+ Position Embedding", { kind: "emb", shape: x, sub: `位置表依（${v.ijPos ? "高, 寬" : "寬, 高"}）的順序內插`, w: [[p + ".patch_embedder.position_embedding_table.weight", [v.positions, v.H]]] }),
      ] : op("Patch Embedding (Conv3d)", { kind: "emb", shape: x,
        w: [[p + ".embeddings.patch_embedding.weight", [v.H, 3, v.temporal, v.patch, v.patch]]] }),
      normGrp(v, "LayerNorm", p + (v.muse ? ".ln_pre" : ".pre_layrnorm"), x),
      v.type ? layerStack(v.type, layer, { x, prefix }) : layer("full", 0, v.depth, "{i}"),
      ...(v.muse ? [
        normGrp(v, "LayerNorm", p + ".ln_post", x),
        v.videoPool > 1 && op("影片 average pool", { kind: "sh", shape: ["I", "P", v.H],
          sub: `只有影片：每 ${v.videoPool}×${v.videoPool} 個 patch 平均成 1 個，P 變成 1/${v.videoPool ** 2}；圖片跳過` }),
        op("空間 patch 合併", { kind: "sh", shape: ["I", "P′", area * v.H] }),
        ...adapter("model.vision_adapter", "fc1", "fc2", ["I", "P′", area * v.H], v.projector, v.projector, false),
        op("GELU", { kind: "ew", shape: ["I", "P′", v.projector] }),
        lin("vision_projection", "model.vision_projection", v.projector, s.H, ["I", "P′", v.projector], false),
        op("RMSNorm（無權重）", { kind: "norm", shape: merged }),
      ] : [
        ...adapter("multi_modal_projector", "linear_1", "linear_2", x, v.projector, s.H, true),
        op("合併相鄰 patch", { kind: "sh", shape: [projected[0], "P′", area * s.H] }),
        ...adapter("patch_merge_mlp", "linear_1", "linear_2", ["I", "P′", area * s.H], v.projector, s.H, true),
      ]),
    ];
  },
};
