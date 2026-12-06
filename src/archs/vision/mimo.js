import { grp, op, res } from "../../lib/graph/ir.js";
import { attnGrp, gatedMlp, layerStack, lin, normGrp } from "../../lib/graph/blocks.js";

export default {
  id: "mimo-vision",
  match: (vc, cfg) => cfg.model_type === "mimo_v2",
  spec(vc, cfg) {
    return { name: "MiMo Vision Transformer", H: vc.hidden_size, I: vc.intermediate_size, nh: vc.num_heads, nkv: vc.num_key_value_heads,
      hd: vc.qk_channels ?? 64, eps: vc.rms_norm_eps ?? 1e-6, act: vc.hidden_act, mlpBias: true, norm: "rms",
      patch: vc.patch_size, temporal: vc.temporal_patch_size, channels: vc.in_channels ?? vc.in_chans,
      merge: vc.spatial_merge_size, window: vc.visual_token_window_size, sink: vc.use_sink,
      depth: vc.depth, fullatt: vc.fullatt_block_indexes,
      types: Array.from({ length: vc.depth }, (_, i) => vc.fullatt_block_indexes.includes(i) ? "full" : "window"),
      audio: cfg.audio_config };
  },
  build(s) {
    const v = s.vis, x = ["I", "P", v.H], merged = ["I", "P′", v.H * v.merge ** 2];
    const layer = (type, start, count, index) => {
      const p = `visual.blocks.${index}`;
      return grp("Vision Layer", { kind: "layer", shape: x, repeat: count, rvar: "i" }, [
        res(normGrp(v, "RMSNorm", p + ".norm1", x),
          attnGrp({ ...v, ropeSub: "影像高度與寬度的 2D RoPE" }, x, { P: p + ".attn", names: { o: "proj" },
            fused: "qkv", bias: { qkv: true, o: true }, rope: true, sinks: type === "window" && v.sink,
            mask: type === "window" ? ["+ window mask", `視覺視窗大小 ${v.window}`] : null })),
        res(normGrp(v, "RMSNorm", p + ".norm2", x), gatedMlp(v, x, p + ".mlp", v.I)),
      ]);
    };
    return [
      op("pixel_values", { kind: "io", shape: ["I", v.channels, "影格", "高", "寬"] }),
      op("Patch Embedding (Conv3d)", { kind: "emb", shape: x,
        w: [["visual.patch_embed.proj.weight", [v.H, v.channels, v.temporal, v.patch, v.patch]]] }),
      layerStack(v.types, layer, { x, prefix: "visual.blocks" }),
      op("LayerNorm", { kind: "norm", shape: x, w: [["visual.merger.ln_q.weight", [v.H]]] }),
      op("合併相鄰 patch", { kind: "sh", shape: merged }),
      lin("linear_1", "visual.merger.mlp.0", merged[2], merged[2], merged, false),
      op("GELU", { kind: "ew", shape: merged }),
      lin("linear_2", "visual.merger.mlp.2", merged[2], s.H, merged, false),
    ];
  },
  audio(s) {
    const c = s.vis.audio, H = c.input_local_dim, nh = c.input_local_attn_heads, width = H * c.group_size;
    const audio = { H, nh, nkv: nh, hd: H / nh, norm: "rms", eps: 1e-6, act: "silu", ropeTheta: c.rope_theta };
    const x = ["A", c.group_size, H], grouped = ["B", "A", width];
    const base = "audio_encoder.input_local_transformer", p = base + ".layers.{i}";
    return [
      op("audio_codes", { kind: "io", shape: ["A", c.group_size, c.audio_channels], sub: "音訊 tokenizer 的輸出" }),
      grp("Speech Embedding", { kind: "emb", shape: x, repeat: c.audio_channels, rvar: "channel" }, [
        op("查表後加總", { kind: "emb", shape: x, w: [["speech_embeddings.{channel}.weight", [Number(c.speech_vocab_size), H]]] }),
      ]),
      grp("Audio Encoder Layer", { kind: "layer", shape: x, repeat: c.input_local_layers, rvar: "i" }, [
        res(normGrp(audio, "RMSNorm", p + ".input_layernorm", x),
          attnGrp(audio, x, { P: p + ".self_attn", names: { q: "q_proj", k: "k_proj", v: "v_proj", o: "o_proj" },
            bias: { qkv: true }, rope: true, causal: !c.input_full_attention })),
        res(normGrp(audio, "RMSNorm", p + ".post_attention_layernorm", x),
          gatedMlp(audio, x, p + ".mlp", c.input_local_intermediate_size)),
      ]),
      c.add_post_norm && normGrp(audio, "Final RMSNorm", base + ".norm", x),
      op("合併同組的音訊向量", { kind: "sh", shape: grouped }),
      lin("linear_1", "audio_encoder.projection.mlp.0", width, width * 4, grouped, false),
      op("GELU", { kind: "ew", shape: ["B", "A", width * 4] }),
      lin("linear_2", "audio_encoder.projection.mlp.2", width * 4, s.H, ["B", "A", width * 4], false),
    ];
  },
};
