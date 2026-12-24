import { grp, op, res } from "../../lib/graph/ir.js";
import { actName, attnGrp, gatedMlp, lin, normGrp } from "../../lib/graph/blocks.js";

const project = (path, x, H) => [
  op("RMSNorm（無權重）", { kind: "norm", shape: x }),
  lin("embedding_projection", path + ".embedding_projection", x.at(-1), H, x, false),
];

export default {
  id: "gemma4-vision",
  match: c => c.model_type === "gemma4_vision",
  spec(c, cfg) {
    return { name: "Gemma 4 Vision", H: c.hidden_size, I: c.intermediate_size, depth: c.num_hidden_layers,
      nh: c.num_attention_heads, nkv: c.num_key_value_heads, hd: c.head_dim, norm: "rms", eps: c.rms_norm_eps,
      act: c.hidden_activation, qkNorm: true, ropeTheta: c.rope_parameters?.rope_theta, ropeSub: "依影像座標做 2D RoPE",
      patch: c.patch_size, positions: c.position_embedding_size, standardize: c.standardize, pool: c.pooling_kernel_size,
      audio: cfg.audio_config,
      ...(cfg.model_type === "diffusion_gemma" ? { base: "model.encoder.", crossInput: { label: "影像特徵送進 encoder",
        sub: "prompt（文字 + 影像）先跑一遍 encoder，只留下 KV cache 給 decoder 讀" } } : { base: "model." }) };
  },
  build(s) {
    const v = s.vis, p = v.base + "vision_tower", layer = p + ".encoder.layers.{i}";
    const x = ["I", "P", v.H], pixels = 3 * v.patch ** 2, out = ["I", "P′", v.H];
    return [
      op("pixel_values", { kind: "io", shape: ["I", "P", pixels] }),
      lin("input_proj", p + ".patch_embedder.input_proj", pixels, v.H, ["I", "P", pixels], false),
      op("+ 二維位置嵌入", { kind: "emb", shape: x,
        w: [[p + ".patch_embedder.position_embedding_table", [2, v.positions, v.H]]] }),
      grp("Vision Layer", { kind: "layer", shape: x, repeat: v.depth, rvar: "i" }, [
        res(normGrp(v, "RMSNorm", layer + ".input_layernorm", x),
          attnGrp(v, x, { P: layer + ".self_attn", names: { q: "q_proj.linear", k: "k_proj.linear",
            v: "v_proj.linear", o: "o_proj.linear" }, bias: {}, unscaled: true, rope: true, vNorm: true }),
          normGrp(v, "RMSNorm", layer + ".post_attention_layernorm", x)),
        res(normGrp(v, "RMSNorm", layer + ".pre_feedforward_layernorm", x),
          gatedMlp(v, x, layer + ".mlp", v.I, { gate: "gate_proj.linear", up: "up_proj.linear", down: "down_proj.linear" }),
          normGrp(v, "RMSNorm", layer + ".post_feedforward_layernorm", x)),
      ]),
      op("Spatial Average Pool", { kind: "sh", shape: out, sub: `合併 ${v.pool}×${v.pool} 個 patch` }),
      v.standardize && op("標準化視覺特徵", { kind: "ew", shape: out, sub: "(x − bias) × scale，逐通道",
        w: [[p + ".std_bias", [v.H]], [p + ".std_scale", [v.H]]] }),
      ...project(v.base + "embed_vision", out, s.H),
    ];
  },
  audio(s) {
    const c = s.vis.audio, H = c.hidden_size, nh = c.num_attention_heads, hd = H / nh;
    const a = { H, nh, nkv: nh, hd, norm: "rms", eps: c.rms_norm_eps }, p = "model.audio_tower";
    const sub = p + ".subsample_conv_projection", x = ["B", "A", H], l = p + ".layers.{i}";
    const conv = l + ".lconv1d", ffn = ["B", "A", 4 * H];
    const ff = n => {
      const f = l + ".feed_forward" + n;
      return res(normGrp(a, "RMSNorm", f + ".pre_layer_norm", x),
        lin("ffw_layer_1", f + ".ffw_layer_1.linear", H, 4 * H, x, false),
        op(actName(c.hidden_act), { kind: "ew", shape: ffn }),
        lin("ffw_layer_2", f + ".ffw_layer_2.linear", 4 * H, H, ffn, false),
        normGrp(a, "RMSNorm", f + ".post_layer_norm", x),
        op(`× ${c.residual_weight}`, { kind: "ew", shape: x }));
    };
    const [first, second] = c.subsampling_conv_channels, flat = (first / 4) * second;
    const out = ["B", "A", c.output_proj_dims];
    return [
      op("input_features", { kind: "io", shape: ["B", "frames", first], sub: "音訊頻譜特徵" }),
      ...[first, second].map((width, i) => {
        const path = sub + ".layer" + i;
        return op("Conv2d 下採樣 + LayerNorm + ReLU", { kind: "mm", shape: ["B", `frames/${2 ** (i + 1)}`, "頻率", width],
          w: [[path + ".conv.weight", [width, i === 0 ? 1 : first, 3, 3]], [path + ".norm.weight", [width]]] });
      }),
      lin("input_proj_linear", sub + ".input_proj_linear", flat, H, ["B", "A", flat], false),
      grp("Audio Encoder Layer", { kind: "layer", shape: x, repeat: c.num_hidden_layers, rvar: "i" }, [
        ff(1),
        res(normGrp(a, "RMSNorm", l + ".norm_pre_attn", x),
          attnGrp({ ...a, attnSoftcap: c.attention_logit_cap }, x, {
            P: l + ".self_attn", names: { q: "q_proj.linear", k: "k_proj.linear", v: "v_proj.linear", o: "post.linear" },
            bias: {}, unscaled: true,
            scoreBias: op("+ 相對位置分數", { kind: "mm", shape: ["B", nh, "A", "A"],
              w: [[l + ".self_attn.relative_k_proj.weight", [H, H]], [l + ".self_attn.per_dim_scale", [hd]]] }),
            mask: ["+ chunked attention mask", `區塊 ${c.attention_chunk_size}，左側 ${c.attention_context_left}，右側 ${c.attention_context_right}`],
          }), normGrp(a, "RMSNorm", l + ".norm_post_attn", x)),
        res(normGrp(a, "RMSNorm", conv + ".pre_layer_norm", x),
          lin("linear_start", conv + ".linear_start.linear", H, 2 * H, x, false),
          op("GLU", { kind: "ew", shape: x }),
          op("Depthwise causal Conv1d", { kind: "mm", shape: x, w: [[conv + ".depthwise_conv1d.weight", [H, 1, c.conv_kernel_size]]] }),
          normGrp(a, "RMSNorm", conv + ".conv_norm", x), op(actName(c.hidden_act), { kind: "ew", shape: x }),
          lin("linear_end", conv + ".linear_end.linear", H, H, x, false)),
        ff(2), normGrp(a, "RMSNorm", l + ".norm_out", x),
      ]),
      lin("output_proj", p + ".output_proj", H, c.output_proj_dims, x, true),
      ...project("model.embed_audio", out, s.H),
    ];
  },
};
