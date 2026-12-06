/* GPT-2：learned 位置 embedding、Pre-LN、Conv1D（權重轉置）、c_attn 一次算出 QKV */
import { root, res, op, par, grp } from "../lib/graph/ir.js";
import { k } from "../lib/keypointTopics.js";
import { attnGrp, mlp2, normGrp, embedding } from "../lib/graph/blocks.js";
import { fmtBytes } from "../lib/format.js";
import { makeKv } from "../lib/kvcache.js";

export default {
  id: "gpt2",
  name: "GPT-2",
  modelTypes: ["gpt2"],
  spec(c) {
    const H = c.n_embd, nh = c.n_head;
    return { H, L: c.n_layer, nh, nkv: nh, hd: H / nh, I: c.n_inner || 4 * H, V: c.vocab_size,
      maxPos: c.n_positions, act: c.activation_function || "gelu_new", norm: "layer", eps: c.layer_norm_epsilon ?? 1e-5, tie: true };
  },
  build(s) {
    const B = "B", T = "T", x = [B, T, s.H], L = "h.{i}";
    const attn = attnGrp(s, x, { P: L + ".attn", names: { q: "q", k: "k", v: "v", o: "c_proj" }, rope: false, causal: true, bias: { qkv: true, o: true }, conv1d: true, fused: "c_attn" });
    return root(
      op("input_ids", { kind: "io", shape: [B, T] }),
      par([{ label: "TOKEN", c: [embedding(s, x, "wte.weight")] },
           { label: "POSITION", c: [op("Position Embedding", { kind: "rope", shape: x, sub: `learned · ${s.maxPos} × ${s.H}`, w: [["wpe.weight", [s.maxPos, s.H]]] })] }]),
      op("相加", { kind: "ew", shape: x }),
      grp("Transformer Block", { kind: "layer", shape: x, repeat: s.L, rvar: "i" }, [
        res(normGrp(s, "LayerNorm (ln_1)", L + ".ln_1", x), attn),
        res(normGrp(s, "LayerNorm (ln_2)", L + ".ln_2", x), mlp2(s, x, { P: L + ".mlp", up: "c_fc", down: "c_proj", I: s.I, conv1d: true }))]),
      normGrp(s, "Final LayerNorm (ln_f)", "ln_f", x),
      op("LM Head", { kind: "emb", shape: [B, T, s.V], sub: `${s.H} → ${s.V} · 與 wte 共用權重` }),
      op("logits", { kind: "io", shape: [B, T, s.V] }));
  },
  kv: s => makeKv([{ name: "Attention 層", layers: s.L, elems: 2 * s.nkv * s.hd, what: `2（K 和 V）× ${s.nkv} 個 head × head_dim ${s.hd}` }]),
  keyPoints: (s, { kv }) => ({
    infer: [k("mem", `MHA：KV cache 每 token ${fmtBytes(kv.perTok)}。`), k("ctx", `學習式絕對位置，只有 ${s.maxPos} 個位置，不能超過這個長度。`)],
    train: [k("stable", "Pre-LN：LayerNorm 在 attention / MLP 前面，最後再一個 ln_f，比原始 Transformer 的 Post-LN 好訓練。"),
      k("arch", "Linear 用 Conv1D 實作，權重是 [in, out]（轉置過），轉換 checkpoint 時要注意。"), k("arch", "LM head 與 wte 共用同一個矩陣。")],
  }),
};
