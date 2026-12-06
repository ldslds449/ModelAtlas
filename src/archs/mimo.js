import { grp, op, res, root } from "../lib/graph/ir.js";
import { attnGrp, embedding, gatedMlp, layerStack, lmHead, moeGrp, normGrp } from "../lib/graph/blocks.js";
import { makeKv } from "../lib/kvcache.js";

export default {
  id: "mimo",
  name: "MiMo-V2",
  modelTypes: ["mimo_v2"],
  spec(c) {
    return { H: c.hidden_size, L: c.num_hidden_layers, I: c.intermediate_size, V: c.vocab_size,
      nh: c.num_attention_heads, nkv: c.num_key_value_heads, hd: c.head_dim, vd: c.v_head_dim,
      maxPos: c.max_position_embeddings, sliding: c.sliding_window, rotary: c.partial_rotary_factor, ropeTheta: c.rope_theta,
      local: { nh: c.swa_num_attention_heads, nkv: c.swa_num_key_value_heads, hd: c.swa_head_dim,
        vd: c.swa_v_head_dim, ropeTheta: c.swa_rope_theta },
      norm: "rms", eps: c.layernorm_epsilon, tie: c.tie_word_embeddings, act: c.hidden_act,
      valueScale: c.attention_value_scale, fusedQkv: c.attention_projection_layout === "fused_qkv",
      localSink: c.add_swa_attention_sink_bias, fullSink: c.add_full_attention_sink_bias,
      layerTypes: c.hybrid_layer_pattern.map(type => type ? "sliding_attention" : "full_attention"),
      ffnTypes: c.hybrid_layer_pattern.map((_, i) =>
        (Array.isArray(c.moe_layer_freq) ? c.moe_layer_freq[i] : i % (c.moe_layer_freq ?? 1) === 0) ? "moe" : "dense"),
      moe: { E: c.n_routed_experts, I: c.moe_intermediate_size, k: c.num_experts_per_tok,
        router: c.scoring_func, normTopk: c.norm_topk_prob, correctionBias: c.topk_method === "noaux_tc",
        correctionPath: ".gate.e_score_correction_bias" } };
  },
  build(s) {
    const x = ["B", "T", s.H], keys = s.layerTypes.map((type, i) => type + "|" + s.ffnTypes[i]);
    const layer = (key, start, count, index) => {
      const [type, ffn] = key.split("|"), local = type === "sliding_attention", p = `model.layers.${index}`;
      const a = local ? { ...s, ...s.local } : { ...s, sliding: null };
      return grp(local ? "Decoder Layer（local）" : "Decoder Layer（global）", { kind: "layer", shape: x, repeat: count, rvar: "i" }, [
        res(normGrp(s, "RMSNorm", p + ".input_layernorm", x),
          attnGrp(a, x, { P: p + ".self_attn", names: { q: "q_proj", k: "k_proj", v: "v_proj", o: "o_proj" },
            bias: {}, rope: true, causal: true, fused: s.fusedQkv ? "qkv_proj" : null, rotaryDim: Math.floor(a.hd * s.rotary),
            valueDim: a.vd, valueScale: s.valueScale, sinks: local ? s.localSink : s.fullSink, sinkName: "attention_sink_bias" })),
        res(normGrp(s, "RMSNorm", p + ".post_attention_layernorm", x),
          ffn === "moe" ? moeGrp(s, x, p + ".mlp") : gatedMlp(s, x, p + ".mlp", s.I)),
      ]);
    };
    return root(op("input_ids", { kind: "io", shape: ["B", "T"] }), embedding(s, x, "model.embed_tokens.weight"),
      layerStack(keys, layer, { x }), normGrp(s, "Final RMSNorm", "model.norm", x), lmHead(s, x),
      op("logits", { kind: "io", shape: ["B", "T", s.V] }));
  },
  kv(s) {
    const local = s.layerTypes.filter(type => type === "sliding_attention").length;
    return makeKv([
      { name: "Full attention", layers: s.L - local, elems: s.nkv * (s.hd + s.vd), what: "K + V" },
      { name: "Sliding window", layers: local, elems: s.local.nkv * (s.local.hd + s.local.vd), what: "K + V", window: s.sliding },
    ]);
  },
};
