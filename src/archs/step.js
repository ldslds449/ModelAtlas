import { grp, op, res, root } from "../lib/graph/ir.js";
import { attnGrp, embedding, gatedMlp, layerStack, lin, lmHead, normGrp } from "../lib/graph/blocks.js";
import { makeKv } from "../lib/kvcache.js";

export default {
  id: "step3p5",
  name: "Step 3.5",
  modelTypes: ["step3p5"],
  spec(c) {
    const routed = new Set(c.moe_layers_enum.split(",").map(Number));
    const layerTypes = c.layer_types.slice(0, c.num_hidden_layers);
    return { H: c.hidden_size, L: c.num_hidden_layers, I: c.intermediate_size, V: c.vocab_size,
      nh: c.num_attention_heads, nkv: c.num_attention_groups, hd: c.head_dim, maxPos: c.max_position_embeddings,
      localHeads: c.attention_other_setting.num_attention_heads, localKv: c.attention_other_setting.num_attention_groups,
      norm: "rms", eps: c.rms_norm_eps ?? 1e-5, centeredNorm: c.zero_centered, qkNorm: c.use_qk_norm,
      tie: c.tie_word_embeddings, act: "silu", sliding: c.sliding_window, layerTypes,
      ropeTheta: c.rope_theta, ropeType: c.rope_scaling?.rope_type, ropeScalingTypes: c.yarn_only_types,
      rotaryFactors: c.partial_rotary_factors, attnGate: c.use_head_wise_attn_gate, routerBias: c.use_moe_router_bias,
      ffnTypes: layerTypes.map((_, i) => routed.has(i) ? "moe" : "dense"),
      moe: { E: c.moe_num_experts, k: c.moe_top_k, I: c.moe_intermediate_size, sharedI: c.share_expert_dim,
        router: c.moe_router_activation, normTopk: c.norm_expert_weight, scale: c.moe_router_scaling_factor } };
  },
  build(s) {
    const x = ["B", "T", s.H], { E, I, k, sharedI } = s.moe;
    const keys = s.layerTypes.map((type, i) => [type, s.ffnTypes[i], s.ropeTheta[i], s.rotaryFactors[i]].join("|"));
    const layer = (key, start, count, index) => {
      const [type, ffn] = key.split("|"), local = type === "sliding_attention";
      const p = `model.layers.${index}`, m = p + ".moe", routed = ["B", "T", k];
      const a = { ...s, nh: local ? s.localHeads : s.nh, nkv: local ? s.localKv : s.nkv,
        sliding: local ? s.sliding : null, ropeTheta: s.ropeTheta[start],
        ropeType: s.ropeScalingTypes.includes(type) ? s.ropeType : null };
      return grp(local ? "Decoder Layer（local）" : "Decoder Layer（global）", { kind: "layer", shape: x, repeat: count, rvar: "i" }, [
        res(normGrp(s, "RMSNorm", p + ".input_layernorm", x),
          attnGrp(a, x, { P: p + ".self_attn", names: { q: "q_proj", k: "k_proj", v: "v_proj", o: "o_proj" },
            bias: {}, rope: true, causal: true, rotaryDim: s.hd * s.rotaryFactors[start],
            attnGate: s.attnGate ? a.nh : 0, attnGateName: "g_proj" })),
        res(normGrp(s, "RMSNorm", p + ".post_attention_layernorm", x), ffn === "dense"
          ? gatedMlp(s, x, p + ".mlp", s.I)
          : grp("MoE", { kind: "mlp", shape: x }, [
            lin("router", m + ".gate", s.H, E, x, false),
            op("sigmoid → top-k", { kind: "sm", shape: routed, w: s.routerBias ? [[m + ".router_bias", [E]]] : undefined }),
            op("Gate / up projections", { kind: "mm", shape: [...routed, I],
              w: [[m + ".gate_proj.weight", [E, I, s.H]], [m + ".up_proj.weight", [E, I, s.H]]] }),
            op("SwiGLU", { kind: "ew", shape: [...routed, I] }),
            op("down_proj", { kind: "mm", shape: [...routed, s.H], w: [[m + ".down_proj.weight", [E, s.H, I]]] }),
            gatedMlp(s, x, p + ".share_expert", sharedI, null, "Shared Expert"),
            op("加權相加", { kind: "ew", shape: x }),
          ])),
      ]);
    };
    return root(op("input_ids", { kind: "io", shape: ["B", "T"] }), embedding(s, x, "model.embed_tokens.weight"),
      layerStack(keys, layer, { x }), normGrp(s, "Final RMSNorm", "model.norm", x), lmHead(s, x),
      op("logits", { kind: "io", shape: ["B", "T", s.V] }));
  },
  kv(s) {
    const local = s.layerTypes.filter(type => type === "sliding_attention").length;
    return makeKv([
      { name: "Full attention", layers: s.L - local, elems: 2 * s.nkv * s.hd, what: "K + V" },
      { name: "Sliding window", layers: local, elems: 2 * s.localKv * s.hd, what: "K + V", window: s.sliding },
    ]);
  },
};
