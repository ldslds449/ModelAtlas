import { makeKv } from "../lib/kvcache.js";
import { grp, op, res, root } from "../lib/graph/ir.js";
import { attnGrp, embedding, gatedMlp, layerStack, lin, lmHead, moeGrp, normGrp } from "../lib/graph/blocks.js";

const attention = ["full_attention", "sliding_attention"];
const ffnNames = { gate: "w1", up: "w3", down: "w2" };

function shortConv(s, x, path) {
  const { H, kernel, bias } = s;
  const weights = [[path + ".conv.weight", [H, 1, kernel]]];
  if (bias) weights.push([path + ".conv.bias", [H]]);
  return grp("Short Convolution", { kind: "attn", shape: x }, [
    lin("in_proj", path + ".in_proj", H, 3 * H, x, bias),
    op("Split → B, C, x", { kind: "sh", shape: x }),
    op("B ⊙ x", { kind: "ew", shape: x }),
    op("Depthwise causal Conv1d", { kind: "mm", shape: x, sub: `kernel ${kernel}`, w: weights }),
    op("C ⊙ conv(B ⊙ x)", { kind: "ew", shape: x }),
    lin("out_proj", path + ".out_proj", H, H, x, bias),
  ]);
}

export default {
  id: "lfm",
  name: "Liquid Foundation Model",
  modelTypes: ["lfm2", "lfm2_moe", "lfm3"],
  spec(c, cfg, { mt }) {
    const v3 = mt === "lfm3", L = c.num_hidden_layers;
    let I = c.intermediate_size ?? c.block_ff_dim;
    if (mt === "lfm2" && c.block_auto_adjust_ff_dim !== false) {
      const multiple = c.block_multiple_of ?? 256;
      I = Math.ceil(Math.floor(Math.floor(2 * I / 3) * (c.block_ffn_dim_multiplier ?? 1)) / multiple) * multiple;
    }
    return {
      H: c.hidden_size, L, nh: c.num_attention_heads, nkv: c.num_key_value_heads,
      hd: c.head_dim ?? c.hidden_size / c.num_attention_heads, I, V: c.vocab_size,
      maxPos: c.max_position_embeddings, act: "silu", norm: "rms", eps: c.norm_eps,
      tie: c.tie_word_embeddings ?? true, qkNorm: true, v3, kernel: c.conv_L_cache, bias: c.conv_bias,
      sandwich: c.use_sandwich_norm, sliding: c.sliding_window, ropeTheta: c.rope_theta ?? c.rope_parameters?.full_attention?.rope_theta ?? 10000,
      rope: c.rope_parameters,
      moe: mt === "lfm2_moe" ? { E: c.num_experts, k: c.num_experts_per_tok, I: c.moe_intermediate_size,
        expertNames: ffnNames, router: "sigmoid", normTopk: c.norm_topk_prob } : null,
      ffnTypes: mt === "lfm2_moe" ? Array.from({ length: L }, (_, i) => i < c.num_dense_layers ? "dense" : "moe") : null,
      layerTypes: c.layer_types ?? Array.from({ length: L }, (_, i) => c.full_attn_idxs.includes(i) ? "full_attention" : "conv"),
    };
  },
  build(s) {
    const x = ["B", "T", s.H];
    const layer = (key, start, count, index) => {
      const [type, ffn] = key.split("|");
      const path = `model.layers.${index}`, isAttention = attention.includes(type);
      const rope = s.rope?.[type] ?? s.rope;
      const local = {
        ...s, sliding: type === "sliding_attention" ? s.sliding : null,
        ropeTheta: rope?.rope_theta ?? s.ropeTheta,
        ropeSub: rope?.partial_rotary_factor ? `θ = ${rope.rope_theta} · 旋轉 ${rope.partial_rotary_factor * 100}% head 維度` : null,
      };
      const mixer = isAttention ? attnGrp(local, x, {
        P: path + ".self_attn",
        names: { q: "q_proj", k: "k_proj", v: "v_proj", o: s.v3 ? "o_proj" : "out_proj" },
        rope: true, causal: true, bias: {}, qkNormSuffix: s.v3 ? "_norm" : "_layernorm", attnGate: s.v3 ? s.nh : 0,
      }) : shortConv(s, x, path + ".conv");
      const title = type === "sliding_attention" ? "Local Attention Layer" : isAttention ? "Attention Layer" : "Convolution Layer";
      return grp(title, { kind: "layer", shape: x, repeat: count, rvar: "i" }, [
        res(normGrp(s, "Operator RMSNorm", path + ".operator_norm", x), mixer,
          s.sandwich && normGrp(s, "Post-operator RMSNorm", path + ".post_operator_norm", x)),
        res(normGrp(s, "FFN RMSNorm", path + ".ffn_norm", x),
          ffn === "moe" ? moeGrp(s, x, path + ".feed_forward") : gatedMlp(s, x, path + ".feed_forward", s.I, ffnNames),
          s.sandwich && normGrp(s, "Post-FFN RMSNorm", path + ".post_ffn_norm", x)),
      ]);
    };
    return root(op("input_ids", { kind: "io", shape: ["B", "T"] }),
      embedding(s, x, "model.embed_tokens.weight"),
      layerStack(s.layerTypes.map((type, i) => s.ffnTypes ? `${type}|${s.ffnTypes[i]}` : type), layer, { x }),
      normGrp(s, "Final RMSNorm", "model.embedding_norm", x), lmHead(s, x),
      op("logits", { kind: "io", shape: ["B", "T", s.V] }));
  },
  kv(s) {
    const layers = s.layerTypes.filter(type => attention.includes(type)).length;
    const local = s.layerTypes.filter(type => type === "sliding_attention").length;
    return makeKv([
      { name: "Sliding window", layers: local, elems: 2 * s.nkv * s.hd, what: "K + V", window: s.sliding },
      { name: "Full attention", layers: layers - local, elems: 2 * s.nkv * s.hd, what: "K + V" },
    ], [], { full: 4 * layers * s.nh * s.hd });
  },
};
