/* BERT / RoBERTa：encoder-only、雙向 attention、Post-LN、三種 embedding 相加 */
import { root, res, op, par, grp } from "../lib/graph/ir.js";
import { k } from "../lib/keypointTopics.js";
import { attnGrp, lin, normGrp, embedding } from "../lib/graph/blocks.js";
import { actName } from "../lib/graph/blocks.js";

export default {
  id: "bert",
  name: "BERT / RoBERTa",
  modelTypes: ["bert", "roberta", "xlm-roberta"],
  spec(c, cfg, { arch, mt }) {
    return { H: c.hidden_size, L: c.num_hidden_layers, nh: c.num_attention_heads, nkv: c.num_attention_heads,
      hd: c.hidden_size / c.num_attention_heads, I: c.intermediate_size, V: c.vocab_size, maxPos: c.max_position_embeddings,
      typeVocab: c.type_vocab_size ?? 2, act: c.hidden_act || "gelu", norm: "layer", eps: c.layer_norm_eps ?? 1e-12,
      mlmHead: /MaskedLM|ForPreTraining/.test(arch), roberta: mt !== "bert" };
  },
  build(s) {
    const B = "B", T = "T", x = [B, T, s.H], stem = s.roberta && s.mlmHead ? "roberta." : "";
    const L = stem + "encoder.layer.{i}", E = stem + "embeddings", I3 = [B, T, s.I];
    const lm = s.roberta ? "lm_head" : "cls.predictions";
    const transform = s.roberta ? lm : lm + ".transform";
    const attn = attnGrp(s, x, { P: L + ".attention.self", names: { q: "query", k: "key", v: "value", o: "output.dense" },
      oPath: L + ".attention.output.dense", rope: false, causal: false, bias: { qkv: true, o: true } });
    const ffn = grp("Feed-Forward", { kind: "mlp", shape: x, sub: `${s.H} → ${s.I} → ${s.H} · ${actName(s.act)}` }, [
      lin("intermediate.dense", L + ".intermediate.dense", s.H, s.I, x, true), op(actName(s.act), { kind: "ew", shape: I3 }), lin("output.dense", L + ".output.dense", s.I, s.H, I3, true)]);
    return root(
      op("input_ids + token_type_ids", { kind: "io", shape: [B, T] }),
      par([{ label: "TOKEN", c: [embedding(s, x, E + ".word_embeddings.weight", "Word Embedding")] },
           { label: "POSITION", c: [op("Position Embedding", { kind: "rope", shape: x, sub: `learned · ${s.maxPos} × ${s.H}`, w: [[E + ".position_embeddings.weight", [s.maxPos, s.H]]] })] },
           { label: "SEGMENT", c: [op("Token Type Embedding", { kind: "emb", shape: x, sub: `${s.typeVocab} × ${s.H}`, w: [[E + ".token_type_embeddings.weight", [s.typeVocab, s.H]]] })] }]),
      op("三者相加", { kind: "ew", shape: x }),
      normGrp(s, "LayerNorm", E + ".LayerNorm", x),
      grp("Encoder Layer", { kind: "layer", shape: x, repeat: s.L, rvar: "i", sub: "post-LN：先加 residual 再 normalize" }, [
        res(attn), normGrp(s, "LayerNorm", L + ".attention.output.LayerNorm", x),
        res(ffn), normGrp(s, "LayerNorm", L + ".output.LayerNorm", x)]),
      op("last_hidden_state", { kind: "io", shape: x }),
      s.mlmHead ? grp("MLM Head", { kind: "emb", shape: [B, T, s.V], sub: "預測被遮住的 token" }, [
        lin("dense", transform + ".dense", s.H, s.H, x, true), op(actName(s.act), { kind: "ew", shape: x }),
        normGrp(s, "LayerNorm", transform + (s.roberta ? ".layer_norm" : ".LayerNorm"), x),
        op("decoder", { kind: "mm", shape: [B, T, s.V], sub: `${s.H} → ${s.V} · 與 word embedding 共用權重`, w: [[lm + ".bias", [s.V]]] })])
      : grp("Pooler", { kind: "emb", shape: [B, s.H], sub: "取 [CLS] → Linear → tanh" }, [
        op("取第一個 token", { kind: "sh", shape: [B, s.H] }), lin("pooler.dense", "pooler.dense", s.H, s.H, [B, s.H], true), op("tanh", { kind: "ew", shape: [B, s.H] })]));
  },
  keyPoints: s => ({
    infer: [k("arch", `Encoder：雙向 attention，一次讀完整段文字（最長 ${s.maxPos} 個 token），沒有 KV cache，也不能逐字生成。`),
      k("use", "常見用法是取 [CLS] 或平均的向量做分類、檢索，或接 MLM head 做填空。")],
    train: [k("obj", "預訓練是 Masked Language Model：遮住約 15% 的 token 讓模型猜。"), k("stable", "Post-LN：先加 residual 再 LayerNorm，深的時候需要 learning-rate warmup 才穩。"),
      k("arch", "輸入是 word + position + token type 三個 embedding 相加。")],
  }),
};
