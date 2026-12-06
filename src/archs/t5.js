import { grp, op, par, res, root } from "../lib/graph/ir.js";
import { embedding, gatedMlp, lin, lmHead, mlp2, normGrp } from "../lib/graph/blocks.js";
import { makeKv } from "../lib/kvcache.js";

function attention(s, x, memory, path, causal, relative, biasPath) {
  const [B, T] = x, S = memory[1], width = s.nh * s.hd;
  const scores = [B, s.nh, T, S];
  return grp(memory === x ? "Self-Attention" : "Cross-Attention", { kind: "attn", shape: x }, [
    par(["q", "k", "v"].map(name => {
      const input = name === "q" ? x : memory;
      return { label: name.toUpperCase(), c: [
        lin(name, path + "." + name, s.H, width, input, false),
        op("reshape + transpose", { kind: "sh", shape: [B, s.nh, input[1], s.hd] }),
      ] };
    })),
    op("Q · Kᵀ", { kind: "mm", shape: scores, from: memory === x ? undefined : ["Encoder 輸出"] }),
    relative && op("+ Relative Position Bias", { kind: "ew", shape: scores,
      sub: biasPath ? `${s.buckets} 個相對位置區間` : "共用第一層算出的偏置",
      w: biasPath ? [[biasPath, [s.buckets, s.nh]]] : undefined }),
    op(causal ? "+ causal mask" : "+ padding mask", { kind: "ew", shape: scores }),
    op("softmax", { kind: "sm", shape: scores }),
    op("· V", { kind: "mm", shape: [B, s.nh, T, s.hd] }),
    op("transpose + reshape", { kind: "sh", shape: [B, T, width] }),
    lin("o", path + ".o", width, s.H, [B, T, width], false),
  ]);
}

export default {
  id: "t5",
  name: "T5 / FLAN-T5",
  modelTypes: ["t5"],
  spec(c) {
    const projection = c.feed_forward_proj ?? "relu";
    const gated = projection.startsWith("gated-");
    return { H: c.d_model, L: c.num_layers, decoderLayers: c.num_decoder_layers ?? c.num_layers,
      nh: c.num_heads, nkv: c.num_heads, hd: c.d_kv, I: c.d_ff, V: c.vocab_size,
      maxPos: c.n_positions, norm: "rms", eps: c.layer_norm_epsilon, tie: c.tie_word_embeddings ?? true,
      buckets: c.relative_attention_num_buckets, gated,
      act: projection === "gated-gelu" ? "gelu_new" : projection.replace(/^gated-/, "") };
  },
  build(s) {
    const input = ["B", "S", s.H], output = ["B", "T", s.H];
    const stack = (name, x, depth, decoder) => {
      const block = (index, repeat) => {
        const p = `${name}.block.${index}.layer`, self = p + ".0.SelfAttention";
        const f = p + (decoder ? ".2" : ".1"), mlp = f + ".DenseReluDense";
        return grp(decoder ? "Decoder Layer" : "Encoder Layer", { kind: "layer", shape: x, repeat, rvar: "i" }, [
          res(normGrp(s, "RMSNorm", p + ".0.layer_norm", x),
            attention(s, x, x, self, decoder, true, index === 0 ? self + ".relative_attention_bias.weight" : null)),
          decoder && res(normGrp(s, "RMSNorm", p + ".1.layer_norm", x),
            attention(s, x, input, p + ".1.EncDecAttention", false, false)),
          res(normGrp(s, "RMSNorm", f + ".layer_norm", x), s.gated
            ? gatedMlp(s, x, mlp, s.I, { gate: "wi_0", up: "wi_1", down: "wo" })
            : mlp2(s, x, { P: mlp, up: "wi", down: "wo", I: s.I, bias: false })),
        ]);
      };
      return [block(0), depth > 1 && block("{L1+i}", depth - 1), normGrp(s, "Final RMSNorm", name + ".final_layer_norm", x)];
    };
    return root(
      op("input_ids", { kind: "io", shape: ["B", "S"] }),
      embedding(s, input, "shared.weight"),
      ...stack("encoder", input, s.L, false),
      op("decoder_input_ids", { kind: "io", shape: ["B", "T"] }),
      op("Shared Token Embedding", { kind: "emb", shape: output, sub: "與 encoder 共用權重" }),
      ...stack("decoder", output, s.decoderLayers, true),
      s.tie && op(`× ${s.H}^-0.5`, { kind: "ew", shape: output }),
      lmHead(s, output),
      op("logits", { kind: "io", shape: ["B", "T", s.V] }));
  },
  kv: s => makeKv([{ name: "Decoder self-attention", layers: s.decoderLayers,
    elems: 2 * s.nkv * s.hd, what: "每個生成 token 的 K + V" }], [], {
    notes: ["交叉注意力另外快取 encoder 的 K、V，大小依輸入 token 數而定。"],
  }),
  sections: s => [
    ["架構", [["Encoder 層數", s.L], ["Decoder 層數", s.decoderLayers], ["hidden", s.H], ["詞表", s.V]]],
    ["Attention", [["Encoder", "雙向注意力"], ["Decoder", "因果自注意力 + 交叉注意力"],
      ["位置編碼", `每個 head 學習 ${s.buckets} 個相對距離偏置`]]],
    ["FFN", [["結構", s.gated ? "GeGLU" : "兩層 Linear"], ["中間維度", s.I]]],
  ],
  layers: s => [
    { label: "Encoder", cells: Array(s.L).fill("encoder"),
      legend: { encoder: { name: "雙向注意力", color: "attn", find: /^Encoder Layer$/ } } },
    { label: "Decoder", cells: Array(s.decoderLayers).fill("decoder"),
      legend: { decoder: { name: "因果自注意力 + 交叉注意力", color: "attn", find: /^Decoder Layer$/ } } },
  ],
};
