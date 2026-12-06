import { grp, op, par, res, root } from "../lib/graph/ir.js";
import { attnGrp, embedding, lin, lmHead, mlp2, normGrp } from "../lib/graph/blocks.js";
import { makeKv } from "../lib/kvcache.js";

const layouts = {
  bloom: { stem: "", layers: "h", emb: "word_embeddings", attn: "self_attention", final: "ln_f" },
  falcon: { stem: "transformer", layers: "h", emb: "word_embeddings", attn: "self_attention", final: "ln_f" },
  gpt_neox: { stem: "gpt_neox", layers: "layers", emb: "embed_in", attn: "attention", final: "final_layer_norm" },
  opt: { stem: "model.decoder", layers: "layers", emb: "embed_tokens", attn: "self_attn", final: "final_layer_norm" },
};

export default {
  id: "classic-decoder",
  name: "BLOOM / Falcon / GPT-NeoX / OPT",
  modelTypes: Object.keys(layouts),
  spec(c, cfg, { mt }) {
    const H = c.hidden_size ?? c.n_embed, nh = c.num_attention_heads, hd = H / nh;
    const opt = mt === "opt", falcon = mt === "falcon", neox = mt === "gpt_neox";
    return { H, L: c.num_hidden_layers ?? c.n_layer, nh, hd, nkv: falcon
      ? c.new_decoder_architecture ? c.num_kv_heads : c.multi_query === false ? nh : 1 : nh,
    I: c.intermediate_size ?? c.ffn_dim ?? 4 * H, V: c.vocab_size,
    maxPos: c.max_position_embeddings ?? (mt === "bloom" ? 2048 : null), norm: "layer",
    eps: c.layer_norm_eps ?? c.layer_norm_epsilon ?? 1e-5,
    act: c.hidden_act ?? c.activation_function ?? "gelu", tie: c.tie_word_embeddings ?? true,
    bias: falcon ? c.bias ?? false : c.attention_bias ?? c.enable_bias ?? true,
    ropeTheta: c.rotary_emb_base ?? c.rope_theta ?? 10000, rotaryDim: neox ? Math.floor(hd * (c.rotary_pct ?? 0.25)) : null,
    alibi: c.alibi ?? mt === "bloom", parallel: falcon ? c.parallel_attn !== false || c.new_decoder_architecture
      : neox && c.use_parallel_residual !== false,
    dualNorm: falcon && !!(c.new_decoder_architecture || c.num_ln_in_parallel_attn === 2),
    postNorm: opt && c.do_layer_norm_before === false,
    residualPostNorm: !opt && c.apply_residual_connection_post_layernorm === true,
    finalNorm: !opt || (c.do_layer_norm_before !== false && !c._remove_final_layer_norm),
    embeddingWidth: c.word_embed_proj_dim ?? H };
  },
  build(s) {
    const { stem, layers, emb, attn, final } = layouts[s.mt];
    const base = stem ? stem + "." : "";
    const opt = s.mt === "opt", bloom = s.mt === "bloom", neox = s.mt === "gpt_neox";
    const x = ["B", "T", s.H], embShape = ["B", "T", s.embeddingWidth];
    const p = base + layers + ".{i}";
    const attention = attnGrp(s, x, { P: p + "." + attn, causal: true,
      rope: !opt && !s.alibi, rotaryDim: s.rotaryDim,
      bias: { qkv: s.bias, o: s.bias },
      names: opt ? { q: "q_proj", k: "k_proj", v: "v_proj", o: "out_proj" } : { o: "dense" },
      fused: opt ? null : "query_key_value",
      mask: s.alibi ? ["+ ALiBi + causal mask", "每個 head 依 token 距離加上線性偏置"] : null });
    const ffn = mlp2(s, x, { P: opt ? p : p + ".mlp", up: opt ? "fc1" : "dense_h_to_4h",
      down: opt ? "fc2" : "dense_4h_to_h", I: s.I, bias: s.bias });
    const aNorm = normGrp(s, "LayerNorm", p + (opt ? ".self_attn_layer_norm" : s.dualNorm ? ".ln_attn" : ".input_layernorm"), x);
    const mNorm = normGrp(s, "LayerNorm", p + (opt ? ".final_layer_norm" : s.dualNorm ? ".ln_mlp" : ".post_attention_layernorm"), x);
    const sequential = (norm, block) => s.postNorm ? [res(block), norm]
      : s.residualPostNorm ? [norm, res(block)] : [res(norm, block)];
    const body = s.parallel ? [!neox && !s.dualNorm && aNorm, res(par([
      { label: "Attention", c: [neox || s.dualNorm ? aNorm : null, attention] },
      { label: "MLP", c: [neox || s.dualNorm ? mNorm : null, ffn] },
    ]))] : [...sequential(aNorm, attention), ...sequential(mNorm, ffn)];
    return root(
      op("input_ids", { kind: "io", shape: ["B", "T"] }),
      embedding(s, embShape, base + emb + ".weight"),
      s.embeddingWidth !== s.H && lin("project_in", stem + ".project_in", s.embeddingWidth, s.H, embShape, false),
      opt && op("+ Position Embedding", { kind: "emb", shape: x,
        w: [[stem + ".embed_positions.weight", [s.maxPos + 2, s.H]]] }),
      bloom && normGrp(s, "Embedding LayerNorm", base + "word_embeddings_layernorm", x),
      grp("Decoder Layer", { kind: "layer", shape: x, repeat: s.L, rvar: "i" }, body),
      s.finalNorm && normGrp(s, "Final LayerNorm", base + final, x),
      s.embeddingWidth !== s.H && lin("project_out", stem + ".project_out", s.H, s.embeddingWidth, x, false),
      lmHead({ ...s, H: s.embeddingWidth }, embShape, { path: neox ? "embed_out.weight" : "lm_head.weight" }),
      op("logits", { kind: "io", shape: ["B", "T", s.V] }));
  },
  kv: s => makeKv([{ name: "Attention", layers: s.L, elems: 2 * s.nkv * s.hd, what: "K + V" }]),
  sections: s => [
    ["架構", [["層數", s.L], ["hidden", s.H], ["詞表", s.V], ["殘差順序", s.parallel ? "Attention 與 FFN 並行" : "Attention 後接 FFN"]]],
    ["Attention", [["Heads", `${s.nh} Q / ${s.nkv} KV × ${s.hd}`],
      ["位置編碼", s.alibi ? "ALiBi" : s.mt === "opt" ? "學習式絕對位置" : s.rotaryDim ? `部分 RoPE（${s.rotaryDim} 維）` : "RoPE"]]],
    ["FFN", [["結構", "兩層 Linear"], ["中間維度", s.I]]],
  ],
};
