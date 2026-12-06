import { grp, op, res } from "../../lib/graph/ir.js";
import { attnGrp, lin, mlp2, normGrp } from "../../lib/graph/blocks.js";

export default {
  id: "mllama",
  match: vc => vc.model_type === "mllama_vision_model",
  spec(vc) {
    return { name: "Llama Vision Transformer", crossInput: true, H: vc.hidden_size, I: vc.intermediate_size, nh: vc.attention_heads,
      nkv: vc.attention_heads, hd: vc.hidden_size / vc.attention_heads, eps: vc.norm_eps ?? 1e-5,
      norm: "layer", act: vc.hidden_act, size: vc.image_size, patch: vc.patch_size,
      channels: vc.num_channels, tiles: vc.max_num_tiles, ratios: vc.supported_aspect_ratios.length + 1,
      depth: vc.num_hidden_layers, globalDepth: vc.num_global_layers, output: vc.vision_output_dim };
  },
  build(s) {
    const v = s.vis, p = "model.vision_model", x = ["B", "P", v.H];
    const patches = (v.size / v.patch) ** 2 + 1;
    const tileEmbedding = (name, label) => op(label, { kind: "emb", shape: x,
      w: [[p + "." + name + ".embedding.weight", [v.ratios, v.tiles * v.H]], [p + "." + name + ".gate", [1]]] });
    const stack = (name, depth, gated) => {
      const layer = p + "." + name + ".layers.{i}";
      const gate = kind => gated && op("× tanh(gate)", { kind: "ew", shape: x,
        w: [[layer + ".gate_" + kind, [1]]] });
      return grp(gated ? "Global Vision Layer" : "Vision Layer", { kind: "layer", shape: x, repeat: depth, rvar: "i" }, [
        res(normGrp(v, "LayerNorm", layer + ".input_layernorm", x),
          attnGrp(v, x, { P: layer + ".self_attn", names: { q: "q_proj", k: "k_proj", v: "v_proj", o: "o_proj" }, bias: {} }),
          gate("attn")),
        res(normGrp(v, "LayerNorm", layer + ".post_attention_layernorm", x),
          mlp2(v, x, { P: layer + ".mlp", up: "fc1", down: "fc2", I: v.I }), gate("ffn")),
      ]);
    };
    return [
      op("pixel_values", { kind: "io", shape: ["B", "tiles", v.channels, v.size, v.size] }),
      op("Patch Embedding", { kind: "emb", shape: x, w: [[p + ".patch_embedding.weight", [v.H, v.channels, v.patch, v.patch]]] }),
      tileEmbedding("pre_tile_positional_embedding", "+ Tile Position Embedding"),
      op("Append class token", { kind: "emb", shape: x, w: [[p + ".class_embedding", [v.H]]] }),
      op("+ Gated Position Embedding", { kind: "emb", shape: x,
        w: [[p + ".gated_positional_embedding.embedding", [patches, v.H]],
          [p + ".gated_positional_embedding.tile_embedding.weight", [v.ratios, v.tiles * patches * v.H]],
          [p + ".gated_positional_embedding.gate", [1]]] }),
      normGrp(v, "LayerNorm", p + ".layernorm_pre", x),
      stack("transformer", v.depth, false),
      normGrp(v, "LayerNorm", p + ".layernorm_post", x),
      tileEmbedding("post_tile_positional_embedding", "+ Tile Position Embedding"),
      stack("global_transformer", v.globalDepth, true),
      op("合併中間層與最終視覺特徵", { kind: "sh", shape: ["B", "P", v.output] }),
      lin("multi_modal_projector", "model.multi_modal_projector", v.output, s.H, ["B", "P", v.output], true),
    ];
  },
};
