import { grp, op, res } from "../../lib/graph/ir.js";
import { attnGrp, lin, mlp2, normGrp } from "../../lib/graph/blocks.js";

function hierarchical(s) {
  const { H, temporal } = s.vis, p = "model.visual";
  // The published HMLP checkpoint uses 5×5 RGB tiles, then spatial groups of 4 and 16 and a temporal group of 2.
  const stages = [[75, 128], [512, 320], [5120, 4800], [temporal * 4800, H]];
  return [
    op("pixel_values", { kind: "io", shape: ["I", "P₀", 75] }),
    ...stages.map(([input, output], i) => {
      const x = ["I", `P${i}`, output];
      return grp("HMLP 投影", { kind: "emb", shape: x }, [
        i > 0 && op("合併相鄰空間或時間特徵", { kind: "sh", shape: ["I", `P${i}`, input] }),
        lin("linear_" + i, p + ".layers.linear_" + i, input, output, ["I", `P${i}`, input], false),
        i < stages.length - 1 && normGrp({ norm: "rms", eps: s.eps }, "RMSNorm", p + ".layers.norm_" + i, x),
        i < stages.length - 1 && op("GELU", { kind: "ew", shape: x }),
      ]);
    }),
    s.vis.visionNorm && normGrp({ norm: "rms", eps: s.eps }, "RMSNorm", p + ".final_norm", ["I", "P", H]),
  ];
}

export default {
  id: "inkling-vision",
  match: (c, cfg) => ["inkling_mm_model", "inkling2", "inkling2_loop"].includes(cfg.model_type),
  spec(c, cfg) {
    if (c.vision_encoder_type === "hmlp") {
      return { name: "Inkling HMLP", hmlp: true, H: c.decoder_dmodel, temporal: c.temporal_patch_size,
        visionNorm: c.use_vision_norm, audio: cfg.audio_config };
    }
    const H = c.hidden_size, nh = c.num_attention_heads;
    return { name: "Inkling 2 Vision", H, I: c.mlp_ratio * H, depth: c.num_hidden_layers,
      nh, nkv: nh, hd: H / nh, norm: "layer", eps: c.layer_norm_eps, act: "gelu",
      ropeSub: "依影像座標做 2D RoPE", patch: c.native_patch_size, merge: c.adapter_merge_size,
      positions: c.posemb_grid_size ** 2, temporal: c.temporal_patch_size, middle: c.projection_hidden_dim,
      bias: c.projector_bias };
  },
  build(s) {
    const v = s.vis;
    if (v.hmlp) return hierarchical(s);
    const base = "model.visual", p = base + ".backbone", l = p + ".layers.{i}", x = ["I", "P", v.H];
    const pixels = 3 * v.patch ** 2, width = v.H * v.merge ** 2;
    return [
      op("pixel_values", { kind: "io", shape: ["I", "P", pixels] }),
      lin("Patch Embedding", p + ".embeddings.patch_embedding", pixels, v.H, ["I", "P", pixels], false),
      op("加入 class token 與插值後的位置嵌入", { kind: "emb", shape: x, w: [
        [p + ".embeddings.class_embedding", [v.H]], [p + ".embeddings.cls_position_embedding", [v.H]],
        [p + ".embeddings.position_embedding", [v.positions, v.H]],
      ] }),
      normGrp(v, "LayerNorm", p + ".ln_pre", x),
      grp("Vision Layer", { kind: "layer", shape: x, repeat: v.depth, rvar: "i" }, [
        res(normGrp(v, "LayerNorm", l + ".ln_1", x),
          attnGrp(v, x, { P: l + ".self_attn", names: { q: "q_proj", k: "k_proj", v: "v_proj", o: "out_proj" },
            bias: { qkv: true, o: true }, rope: true }),
          op("LayerScale", { kind: "ew", shape: x, w: [[l + ".ls_1.gamma", [v.H]]] })),
        res(normGrp(v, "LayerNorm", l + ".ln_2", x),
          mlp2(v, x, { P: l + ".mlp", up: "c_fc", down: "c_proj", I: v.I }),
          op("LayerScale", { kind: "ew", shape: x, w: [[l + ".ls_2.gamma", [v.H]]] })),
      ]),
      op("移除 class token，合併 patch", { kind: "sh", shape: ["I", "P′", width] }),
      lin("proj_in", base + ".proj_in", width, v.middle, ["I", "P′", width], v.bias),
      op("GELU", { kind: "ew", shape: ["I", "P′", v.middle] }),
      lin("proj_out", base + ".proj_out", v.middle, s.H, ["I", "P′", v.middle], v.bias),
    ];
  },
  audio(s) {
    const c = s.vis.audio, x = ["B", "A", c.decoder_dmodel];
    return [
      op("log-Mel 頻譜離散化", { kind: "io", shape: ["B", "A", c.n_mel_bins],
        sub: `每個頻帶使用 ${c.mel_vocab_size} 個離散值` }),
      op("頻帶與音量查表後加總", { kind: "emb", shape: x,
        w: [["model.audio.encoder.weight", [c.n_mel_bins * c.mel_vocab_size, c.decoder_dmodel]]] }),
      c.use_audio_norm && normGrp(s, "RMSNorm", "model.audio.final_norm", x),
    ];
  },
};
