/*
 * Gemma 4。DiffusionGemma 用同一套層，但一次去噪一整塊 canvas：
 *   encoder  把 prompt（文字 + 影像）跑一遍，只留下 KV cache；和 decoder 共用所有權重，只有 layer_scalar 各自一份
 *   decoder  讀 encoder 的 KV cache，canvas 內的 token 互相看得到；上一步的 logits 經過 self-conditioning 加回輸入
 */
import { makeKv } from "../lib/kvcache.js";
import { k } from "../lib/keypointTopics.js";
import { grp, op, par, res, root, walk } from "../lib/graph/ir.js";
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
  modelTypes: ["gemma4_text", "gemma4_unified_text", "diffusion_gemma_text"],
  spec(c, cfg, { mt }) {
    const diffusion = mt === "diffusion_gemma_text";
    const L = c.num_hidden_layers, shared = c.num_kv_shared_layers ?? 0;
    return {
      // 沿用較早層 KV 的那些層，checkpoint 仍存著 k / v 的權重，但執行時不會用到
      unused: shared ? [new RegExp(`language_model\\.layers\\.(?:${Array.from({ length: shared }, (_, i) => L - shared + i).join("|")})\\.self_attn\\.(?:k_proj|v_proj|k_norm)\\.`)] : null,
      H: c.hidden_size, L: c.num_hidden_layers, V: c.vocab_size, I: c.intermediate_size,
      nh: c.num_attention_heads, nkv: c.num_key_value_heads, hd: c.head_dim,
      wideHd: c.global_head_dim ?? c.head_dim, globalKv: c.num_global_key_value_heads ?? c.num_key_value_heads,
      maxPos: c.max_position_embeddings, sliding: c.sliding_window, act: c.hidden_activation,
      norm: "rms", eps: c.rms_norm_eps, qkNorm: true, tie: c.tie_word_embeddings ?? true,
      rope: c.rope_parameters, ropeTheta: c.rope_parameters?.full_attention?.rope_theta,
      layerTypes: c.layer_types, shared: c.num_kv_shared_layers ?? 0, doubleWide: c.use_double_wide_mlp,
      tiedKv: c.attention_k_eq_v ?? diffusion, canvas: diffusion ? cfg.canvas_length ?? 256 : 0, bias: c.attention_bias, perLayer: c.hidden_size_per_layer_input,
      visionBidirectional: c.use_bidirectional_attention === "vision",
      perLayerVocab: c.vocab_size_per_layer_input, softcap: c.final_logit_softcapping,
      moe: c.enable_moe_block ?? (diffusion && c.num_experts > 0) ? { E: c.num_experts, I: c.moe_intermediate_size ?? c.expert_intermediate_size,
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
              rope: true, causal: !s.canvas, bias: { qkv:s.bias, o:s.bias }, unscaled: true,
              tiedKv: !local && s.tiedKv, sharedKv: shared, vNorm: true,
              prefixKv: s.canvas ? "P" : null,
              mask: s.canvas ? ["不加 causal mask", local ? `canvas 內雙向，prompt 只看最近 ${s.sliding} 個 token` : "canvas 內雙向，prompt 全部看得到"] : local && s.visionBidirectional ? ["+ attention mask", `文字採 causal window ${s.sliding}，同一圖片內可雙向注意`] : null }),
            normGrp(s, "Post-attention RMSNorm", path + ".post_attention_layernorm", x)),
          res(s.moe ? par([{ label:"Dense", c:dense }, { label:"Routed", c:[expertBlock(s, x, path)] }]) : dense,
            s.moe && op("合併 dense 與 MoE", { kind: "ew", shape: x }),
            normGrp(s, "Post-FFN RMSNorm", path + ".post_feedforward_layernorm", x)),
          p > 0 && res(lin("per_layer_input_gate", path + ".per_layer_input_gate", s.H, p, x, false),
            op(actName(s.act) + " × per-layer embedding", { kind: "ew", shape: ple }),
            lin("per_layer_projection", path + ".per_layer_projection", p, s.H, ple, false),
            normGrp(s, "Per-layer RMSNorm", path + ".post_per_layer_input_norm", x)),
          op("× layer scalar", { kind: "ew", shape: x, ...(s.canvas ? { sub: "encoder、decoder 各自一份", w: [[path + ".layer_scalar", [1]]] } : {}) }),
        ]);
    };
    return root(op("input_ids", { kind: "io", shape: ["B", "T"], sub: s.canvas ? `一塊 canvas，T = ${s.canvas} 個待去噪的 token` : undefined }), embedding(s, x, "model.embed_tokens.weight"),
      op(`× √${s.H}`, { kind: "ew", shape: x }),
      s.canvas > 0 && grp("Self-Conditioning", { kind: "mlp", shape: x, sub: "把上一個去噪步驟的預測加回輸入；第一步是全 0" }, [
        res(op("上一步的 soft embedding", { kind: "mm", shape: x, sub: "softmax(上一步 logits) · embedding 表", from: ["上一個去噪步驟的 logits"] }),
          normGrp(s, "RMSNorm", "model.self_conditioning.pre_norm", x), gatedMlp(s, x, "model.self_conditioning", s.I)),
        op("RMSNorm（無權重）", { kind: "norm", shape: x })]),
      p > 0 && grp("Per-layer Embedding", { kind: "emb", shape: ["B", "T", s.L, p] }, [
        op("Token lookup", { kind: "emb", shape: packed, w: [["model.embed_tokens_per_layer.weight", [s.perLayerVocab, s.L * p]]] }),
        lin("per_layer_model_projection", "model.per_layer_model_projection", s.H, s.L * p, x, false),
        normGrp(s, "Per-layer Projection RMSNorm", "model.per_layer_projection_norm", ["B", "T", s.L, p]),
        op("合併逐層輸入", { kind: "ew", shape: ["B", "T", s.L, p] }),
      ]),
      layerStack(s.layerTypes.map((type, i) => `${type}|${i >= s.L - s.shared ? "shared" : "own"}`), layer, { x }),
      normGrp(s, "Final RMSNorm", "model.norm", x), lmHead(s, x),
      s.softcap && op("logit soft-cap", { kind: "ew", shape: ["B", "T", s.V], sub: `${s.softcap} · tanh(x / ${s.softcap})` }),
      op("logits", { kind: "io", shape: ["B", "T", s.V], sub: s.canvas ? "同時預測整塊 canvas，重複幾步後定案，再接下一塊" : undefined }));
  },
  /** DiffusionGemma：encoder 只有 layer_scalar 是自己的權重，和 decoder 的畫在同一格 */
  afterRename(g, s) {
    if (s.canvas) walk(g, n => { if (n.label === "× layer scalar") n.w.push([n.w[0][0].replace("model.decoder.", "model.encoder.language_model."), [1]]); });
  },
  keyPoints(s) {
    if (!s.canvas) return {};
    return { infer: [
      k("arch", `不是一個字一個字生成：每次放一塊 ${s.canvas} 個 token 的 canvas，雙向 attention 一起猜，反覆修正後再接下一塊。`),
      k("mem", "KV cache 只存 prompt 和已經定案的內容；去噪時 decoder 只讀不寫，每一步不會讓 cache 變大。"),
    ], train: [k("obj", "Self-conditioning：把上一步的預測當成輸入的一部分，訓練時只對部分樣本開啟，讓模型學會修正自己前一步的結果。")] };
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
