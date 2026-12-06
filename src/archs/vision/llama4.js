import { grp, op, res } from "../../lib/graph/ir.js";
import { attnGrp, lin, mlp2, normGrp } from "../../lib/graph/blocks.js";

export default {
  id: "llama4-vision",
  match: c => c.model_type === "llama4_vision_model",
  spec(c) {
    return { name: "Llama 4 Vision", H: c.hidden_size, I: c.intermediate_size, depth: c.num_hidden_layers,
      nh: c.num_attention_heads, nkv: c.num_attention_heads, hd: c.hidden_size / c.num_attention_heads,
      norm: "layer", eps: c.norm_eps, act: c.hidden_act, ropeTheta: c.rope_theta, ropeSub: "依影像座標做 2D RoPE",
      patch: c.patch_size, size: c.image_size, channels: c.num_channels, shuffle: c.pixel_shuffle_ratio,
      mid: c.projector_input_dim, out: c.vision_output_dim };
  },
  build(s) {
    const v = s.vis, p = "vision_model", l = p + ".model.layers.{i}";
    const n = (v.size / v.patch) ** 2, x = ["I", n + 1, v.H], inD = v.channels * v.patch ** 2;
    const shuffled = ["I", n * v.shuffle ** 2, v.H / v.shuffle ** 2], out = ["I", shuffled[1], v.out];
    return [
      op("pixel_values", { kind: "io", shape: ["I", v.channels, v.size, v.size] }),
      op("Unfold 影像 patch", { kind: "sh", shape: ["I", n, inD] }),
      lin("Patch Embedding", p + ".patch_embedding.linear", inD, v.H, ["I", n, inD], false),
      op("加入 class token 與位置嵌入", { kind: "emb", shape: x,
        w: [[p + ".class_embedding", [v.H]], [p + ".positional_embedding_vlm", [n + 1, v.H]]] }),
      normGrp(v, "LayerNorm", p + ".layernorm_pre", x),
      grp("Vision Layer", { kind: "layer", shape: x, repeat: v.depth, rvar: "i" }, [
        res(normGrp(v, "LayerNorm", l + ".input_layernorm", x),
          attnGrp(v, x, { P: l + ".self_attn", names: { q: "q_proj", k: "k_proj", v: "v_proj", o: "o_proj" },
            bias: { qkv: true, o: true }, rope: true })),
        res(normGrp(v, "LayerNorm", l + ".post_attention_layernorm", x),
          mlp2(v, x, { P: l + ".mlp", up: "fc1", down: "fc2", I: v.I })),
      ]),
      normGrp(v, "LayerNorm", p + ".layernorm_post", x),
      op("去掉 class token，重排空間與通道維度", { kind: "sh", shape: shuffled }),
      lin("fc1", p + ".vision_adapter.mlp.fc1", shuffled[2], v.mid, shuffled, false),
      op("GELU", { kind: "ew", shape: ["I", shuffled[1], v.mid] }),
      lin("fc2", p + ".vision_adapter.mlp.fc2", v.mid, v.out, ["I", shuffled[1], v.mid], false),
      op("GELU", { kind: "ew", shape: out }),
      lin("linear_1", "multi_modal_projector.linear_1", v.out, s.H, out, false),
    ];
  },
};
