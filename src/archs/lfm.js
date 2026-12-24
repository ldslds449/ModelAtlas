import { makeKv } from "../lib/kvcache.js";
import { grp, op, par, res, root } from "../lib/graph/ir.js";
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

export function lfmSpec(c, cfg, { mt }) {
  const v3 = mt === "lfm3", L = c.num_hidden_layers;
  let I = c.intermediate_size ?? c.block_ff_dim;
  if (mt === "lfm2" && c.block_auto_adjust_ff_dim !== false) {
    const multiple = c.block_multiple_of ?? 256;
    I = Math.ceil(Math.floor(Math.floor(2 * I / 3) * (c.block_ffn_dim_multiplier ?? 1)) / multiple) * multiple;
  }
  const speech = cfg?.depth_config && { books: cfg.num_codebooks, codes: cfg.codebook_size, steps: cfg.maskgit_schedule ?? [cfg.num_codebooks],
    depth: lfmSpec(cfg.depth_config, null, { mt: cfg.depth_config.model_type }) };
  return {
    speech, H: c.hidden_size, L, nh: c.num_attention_heads, nkv: c.num_key_value_heads,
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
}

/** 一疊 LFM 層；prefix 是層的路徑。語音編碼器、depth decoder 也用同一種層 */
export function lfmLayers(s, x, prefix = "model.layers", { causal = true, mask = null } = {}) {
  const layer = (key, start, count, index) => {
    const [type, ffn] = key.split("|");
    const path = `${prefix}.${index}`, isAttention = attention.includes(type);
    const rope = s.rope?.[type] ?? s.rope;
    const local = {
      ...s, sliding: type === "sliding_attention" ? s.sliding : null,
      ropeTheta: rope?.rope_theta ?? s.ropeTheta,
      ropeSub: rope?.partial_rotary_factor ? `θ = ${rope.rope_theta} · 旋轉 ${rope.partial_rotary_factor * 100}% head 維度` : null,
    };
    const mixer = isAttention ? attnGrp(local, x, {
      P: path + ".self_attn",
      names: { q: "q_proj", k: "k_proj", v: "v_proj", o: s.v3 ? "o_proj" : "out_proj" },
      rope: true, causal, mask, bias: {}, qkNormSuffix: s.v3 ? "_norm" : "_layernorm", attnGate: s.v3 ? s.nh : 0,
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
  return layerStack(s.layerTypes.map((type, i) => s.ffnTypes ? `${type}|${s.ffnTypes[i]}` : type), layer, { x, prefix });
}

/** LFM3-Omni：語音輸出。語言模型每產生一個語音 frame，depth decoder 用 MaskGIT 幾步內填完這個 frame 的所有 codebook */
function speechOutput(g, s) {
  const { depth: d, books, codes, steps } = s.speech, p = "model.depth_decoder", x = ["B", books, d.H];
  const e = g.c.findIndex(n => n.label === "Token Embedding"), X = g.c[e].shape;
  g.c.splice(e + 1, 0, op("Codebook Embedding", { kind: "emb", shape: X, sub: `已產生的語音 frame：${books} 個 codebook 各查一次再相加`,
    w: [["model.codebook_embedding.weight", [books * codes, s.H]]] }));
  const i = g.c.findIndex(n => n.label === "LM Head");
  const embed = `${p}.depth_embeddings.{k}`;
  g.c.push(par([{ label: "文字", c: g.c.splice(i) }, { label: "語音", c: [
    grp("Depth Decoder", { kind: "emb", shape: [...x.slice(0, 2), codes], sub: `每個 frame 跑 ${steps.length} 步，各填 ${steps.join(" / ")} 個 codebook` }, [
      op("取一個語音位置的 hidden state", { kind: "sh", shape: ["B", s.H] }),
      lin("depth_linear", p + ".depth_linear", s.H, books * d.H, ["B", s.H], true),
      op("reshape", { kind: "sh", shape: x, sub: `${books} 個 codebook 各一格` }),
      op("+ codebook embedding 或 mask", { kind: "emb", shape: x, sub: "已填的 codebook 加自己的 embedding，還沒填的加 mask embedding", w: [[p + ".mask_embedding", [d.H]]] }),
      lfmLayers(d, x, p + ".model.layers", { causal: false, mask: ["不加 mask", `${books} 個 codebook 互相看得到`] }),
      normGrp(d, "Final RMSNorm", p + ".model.embedding_norm", x),
      grp("Codebook Head", { kind: "emb", shape: ["B", codes], repeat: books, rvar: "k", sub: "和輸入的 codebook embedding 共用權重" }, [
        normGrp(d, "RMSNorm", embed + ".embedding_norm", ["B", d.H]),
        op("Linear", { kind: "mm", shape: ["B", codes], sub: `${d.H} → ${codes}`, w: [[embed + ".embedding.weight", [codes, d.H]]] })])]),
    op("語音 codes", { kind: "io", shape: ["B", books], sub: "交給聲碼器還原成波形（不在 checkpoint 裡）" })] }]));
}

export default {
  id: "lfm",
  name: "Liquid Foundation Model",
  modelTypes: ["lfm2", "lfm2_moe", "lfm3"],
  spec: lfmSpec,
  afterRename: (g, s) => s.speech && speechOutput(g, s),
  build(s) {
    const x = ["B", "T", s.H];
    return root(op("input_ids", { kind: "io", shape: ["B", "T"] }),
      embedding(s, x, "model.embed_tokens.weight"),
      lfmLayers(s, x),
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
