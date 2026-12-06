import { makeKv } from "../lib/kvcache.js";
import { grp, op, par, res, root } from "../lib/graph/ir.js";
import { actName, attnGrp, embedding, gatedMlp, layerStack, lin, lmHead, normGrp } from "../lib/graph/blocks.js";

function expertBlock(s, x, path) {
  const H = s.H, { E, I, k } = s.moe, routed = ["B", "T", k];
  return grp("MoE", { kind: "mlp", shape: x }, [
    op("Router RMSNorm + scale", { kind: "norm", shape: x, w: [[path + ".router.scale", [H]]] }),
    lin("router.proj", path + ".router.proj", H, E, x, false),
    op("softmax → top-k → per-expert scale", { kind: "sm", shape: routed, w: [[path + ".router.per_expert_scale", [E]]] }),
    normGrp(s, "Pre-expert RMSNorm", path + ".pre_feedforward_layernorm_2", x),
    op("gate_up_proj", { kind: "mm", shape: [...routed, 2 * I], w: [[path + ".experts.gate_up_proj", [E, 2 * I, H]]] }),
    op(`${actName(s.act)}(gate) × up`, { kind: "ew", shape: [...routed, I] }),
    op("down_proj", { kind: "mm", shape: [...routed, H], w: [[path + ".experts.down_proj", [E, H, I]]] }),
    op("加權相加", { kind: "ew", shape: x }),
    normGrp(s, "Post-expert RMSNorm", path + ".post_feedforward_layernorm_2", x),
  ]);
}

export default {
  id: "gemma4",
  name: "Gemma 4",
  modelTypes: ["gemma4_text", "gemma4_unified_text"],
  spec(c) {
    return {
      H: c.hidden_size, L: c.num_hidden_layers, V: c.vocab_size, I: c.intermediate_size,
      nh: c.num_attention_heads, nkv: c.num_key_value_heads, hd: c.head_dim,
      wideHd: c.global_head_dim ?? c.head_dim, globalKv: c.num_global_key_value_heads ?? c.num_key_value_heads,
      maxPos: c.max_position_embeddings, sliding: c.sliding_window, act: c.hidden_activation,
      norm: "rms", eps: c.rms_norm_eps, qkNorm: true, tie: c.tie_word_embeddings ?? true,
      rope: c.rope_parameters, ropeTheta: c.rope_parameters?.full_attention?.rope_theta,
      layerTypes: c.layer_types, shared: c.num_kv_shared_layers ?? 0, doubleWide: c.use_double_wide_mlp,
      tiedKv: c.attention_k_eq_v, bias: c.attention_bias, perLayer: c.hidden_size_per_layer_input,
      visionBidirectional: c.use_bidirectional_attention === "vision",
      perLayerVocab: c.vocab_size_per_layer_input, softcap: c.final_logit_softcapping,
      moe: c.enable_moe_block ? { E: c.num_experts, I: c.moe_intermediate_size ?? c.expert_intermediate_size,
        k: c.top_k_experts, sharedI: c.intermediate_size } : null,
    };
  },
  build(s) {
    const x = ["B", "T", s.H], p = s.perLayer, ple = ["B", "T", p], packed = ["B", "T", s.L * p], prefix = "model.layers";
    const layer = (key, start, count, index) => {
      const [type, mode] = key.split("|"), local = type === "sliding_attention", shared = mode === "shared";
      const rope = s.rope?.[type];
      const spec = { ...s, nkv: local ? s.nkv : s.globalKv, hd: local ? s.hd : s.wideHd,
        sliding: local ? s.sliding : null, ropeTheta: rope?.rope_theta,
        ropeSub: rope?.partial_rotary_factor ? `θ = ${rope.rope_theta} · 旋轉 ${rope.partial_rotary_factor * 100}% head 維度` : null };
      const path = `${prefix}.${index}`;
      const dense = [
        normGrp(s, "Pre-FFN RMSNorm", path + ".pre_feedforward_layernorm", x),
        gatedMlp(s, x, path + ".mlp", shared && s.doubleWide ? 2 * s.I : s.I),
        s.moe && normGrp(s, "Post-dense RMSNorm", path + ".post_feedforward_layernorm_1", x),
      ];
      return grp(local ? "Decoder Layer（local）" : "Decoder Layer（global）",
        { kind: "layer", shape: x, repeat: count, rvar: "i", sub: shared ? "沿用同類較早層的 KV" : "" }, [
          res(normGrp(s, "Input RMSNorm", path + ".input_layernorm", x),
            attnGrp(spec, x, { P: path + ".self_attn", names: { q:"q_proj", k:"k_proj", v:"v_proj", o:"o_proj" },
              rope: true, causal: true, bias: { qkv:s.bias, o:s.bias }, unscaled: true,
              tiedKv: !local && s.tiedKv, sharedKv: shared, vNorm: true,
              mask: local && s.visionBidirectional ? ["+ attention mask", `文字採 causal window ${s.sliding}，同一圖片內可雙向注意`] : null }),
            normGrp(s, "Post-attention RMSNorm", path + ".post_attention_layernorm", x)),
          res(s.moe ? par([{ label:"Dense", c:dense }, { label:"Routed", c:[expertBlock(s, x, path)] }]) : dense,
            s.moe && op("合併 dense 與 MoE", { kind: "ew", shape: x }),
            normGrp(s, "Post-FFN RMSNorm", path + ".post_feedforward_layernorm", x)),
          p > 0 && res(lin("per_layer_input_gate", path + ".per_layer_input_gate", s.H, p, x, false),
            op(actName(s.act) + " × per-layer embedding", { kind: "ew", shape: ple }),
            lin("per_layer_projection", path + ".per_layer_projection", p, s.H, ple, false),
            normGrp(s, "Per-layer RMSNorm", path + ".post_per_layer_input_norm", x)),
          op("× layer scalar", { kind: "ew", shape: x }),
        ]);
    };
    return root(op("input_ids", { kind: "io", shape: ["B", "T"] }), embedding(s, x, "model.embed_tokens.weight"),
      op(`× √${s.H}`, { kind: "ew", shape: x }),
      p > 0 && grp("Per-layer Embedding", { kind: "emb", shape: ["B", "T", s.L, p] }, [
        op("Token lookup", { kind: "emb", shape: packed, w: [["model.embed_tokens_per_layer.weight", [s.perLayerVocab, s.L * p]]] }),
        lin("per_layer_model_projection", "model.per_layer_model_projection", s.H, s.L * p, x, false),
        normGrp(s, "Per-layer Projection RMSNorm", "model.per_layer_projection_norm", ["B", "T", s.L, p]),
        op("合併逐層輸入", { kind: "ew", shape: ["B", "T", s.L, p] }),
      ]),
      layerStack(s.layerTypes.map((type, i) => `${type}|${i >= s.L - s.shared ? "shared" : "own"}`), layer, { x }),
      normGrp(s, "Final RMSNorm", "model.norm", x), lmHead(s, x),
      s.softcap && op("logit soft-cap", { kind: "ew", shape: ["B", "T", s.V], sub: `${s.softcap} · tanh(x / ${s.softcap})` }),
      op("logits", { kind: "io", shape: ["B", "T", s.V] }));
  },
  kv(s) {
    const own = s.layerTypes.slice(0, s.L - s.shared);
    const local = own.filter(type => type === "sliding_attention").length, full = own.length - local;
    return makeKv([
      { name: "Sliding window", layers: local, elems: 2 * s.nkv * s.hd, what: "K + V", window: s.sliding },
      { name: "Full attention", layers: full, elems: 2 * s.globalKv * s.wideHd, what: "K + V" },
    ], [], { full: 4 * s.nh * (local * s.hd + full * s.wideHd) });
  },
};
