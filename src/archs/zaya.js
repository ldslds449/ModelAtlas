/*
 * Zyphra ZAYA1：CCA（Compressed Convolutional Attention）+ 每個 token 只用 1 個 expert 的 MoE
 *   - CCA：Q、K 先降維，接起來做兩次因果卷積；V 一半來自目前 token，一半來自前一個 token
 *   - router 是小 MLP，輸入會加上前一層的 router 狀態；輸出比 expert 數多 1 個選項
 *   - residual 和分支輸出各乘一個逐通道的 scale 再加 bias
 *   - Diffusion 版另有輸出頭：一次填一整塊 token，再用低秩的 Markov head 修正相鄰 token
 */
import { makeKv } from "../lib/kvcache.js";
import { grp, op, par, root } from "../lib/graph/ir.js";
import { embedding, headSplit, layerStack, lin, normGrp, lmHead, ropeGrp } from "../lib/graph/blocks.js";
import { k } from "../lib/keypointTopics.js";

function cca(s, x, P) {
  const [B, T, H] = x, { nh, nkv, hd } = s, qk = (nh + nkv) * hd, c = P + ".qkv_proj", vHalf = nkv * hd / 2, h = [B, nh, T, hd];
  const conv = (label, name, per, sub, kernel) => op(label, { kind: "mm", shape: [B, T, qk], sub, w: [[`${c}.${name}.weight`, [qk, per, kernel]], [`${c}.${name}.bias`, [qk]]] });
  return grp("Compressed Convolutional Attention", { kind: "attn", shape: x, sub: `GQA · ${nh} Q / ${nkv} KV heads · head_dim ${hd}（合計 ${nh * hd} 維，只有 hidden 的 ${nh * hd / H * 100}%）` }, [
    par([
      { label: "Q、K", c: [lin("q_proj", c + ".q_proj", H, nh * hd, x, false), lin("k_proj", c + ".k_proj", H, nkv * hd, x, false), op("接起來", { kind: "sh", shape: [B, T, qk] }),
        conv("Depthwise causal Conv1d", "conv_qk_depthwise", 1, `kernel ${s.conv[0]}，每個 channel 各自混合相鄰 token`, s.conv[0]),
        conv("Grouped causal Conv1d", "conv_qk_grouped", hd, `kernel ${s.conv[1]}，同一個 head 內的 channel 互相混合`, s.conv[1]),
        op("L2Norm × 學得的溫度", { kind: "norm", shape: [B, T, qk], sub: "每個 KV head 一個溫度", w: [[P + ".qk_norm.temp", [nkv]]] }),
        ropeGrp(s, [B, "heads", T, s.rotaryDim])] },
      { label: "V", c: [par([{ label: "目前 token", c: [lin("v_proj_current", c + ".v_proj_current", H, vHalf, x, false)] },
        { label: "前一個 token", c: [lin("v_proj_delayed", c + ".v_proj_delayed", H, vHalf, x, false)] }]), op("接起來", { kind: "sh", shape: [B, T, nkv * hd] }), headSplit(nkv, hd, x)] },
    ]),
    op("Q · Kᵀ", { kind: "mm", shape: [B, nh, T, T] }), op("+ attention mask → softmax", { kind: "sm", shape: [B, nh, T, T] }), op("· V", { kind: "mm", shape: h }),
    op("transpose + reshape", { kind: "sh", shape: [B, T, nh * hd] }), lin("o_proj", P + ".o_proj", nh * hd, H, [B, T, nh * hd], false)]);
}

function moe(s, x, P, first) {
  const { E, I } = s.moe, [B, T, H] = x, R = s.routerH, r = [B, T, R], g = P + ".gate", m = g + ".router_mlp";
  return grp("MoE", { kind: "mlp", shape: x, sub: `${E} experts · 每個 token 只用 1 個` }, [
    grp("Router MLP", { kind: "mlp", shape: [B, T, E + 1], sub: `${H} → ${R} → ${E + 1}` }, [
      lin("down_proj", g + ".down_proj", H, R, x, true),
      !first && op("+ 前一層的 router 狀態 × scale", { kind: "ew", shape: r, w: [[g + ".router_states_scale", [R]]] }),
      normGrp(s, "RMSNorm", m + ".norm", r), lin("fc1", m + ".fc1", R, R, r, true), op("GELU", { kind: "ew", shape: r }), lin("fc2", m + ".fc2", R, R, r, true), op("GELU", { kind: "ew", shape: r }),
      lin("out_proj", m + ".out_proj", R, E + 1, r, false)]),
    op("+ 平衡偏差 → top-1", { kind: "sm", shape: [B, T, 1], sub: `${E} 個 expert 之外多 1 個選項`, w: [[g + ".balancing_biases", [E + 1]]] }),
    op("gate_up_proj", { kind: "mm", shape: [B, T, 2 * I], w: [[P + ".experts.gate_up_proj", [E, 2 * I, H]]] }), op("SwiGLU", { kind: "ew", shape: [B, T, I] }),
    op("down_proj", { kind: "mm", shape: x, w: [[P + ".experts.down_proj", [E, H, I]]] })]);
}

export default {
  id: "zaya", name: "Zyphra ZAYA1", modelTypes: ["zaya"],
  spec(c, cfg, { warnings }) {
    const rp = c.rope_parameters?.hybrid ?? c.rope_parameters ?? {}, d = cfg.single_forward;
    warnings.push(`Router 輸出 ${c.num_experts + 1} 個分數，比 expert 多 1 個；多出來的選項依權重 shape 判斷，官方 config 沒有說明用途。`);
    return { H: c.hidden_size, L: c.num_hidden_layers, V: c.vocab_size, I: c.moe_intermediate_size, nh: c.num_attention_heads, nkv: c.num_key_value_heads, hd: c.head_dim,
      maxPos: c.max_position_embeddings, act: c.hidden_act, norm: "rms", eps: c.rms_norm_eps, tie: c.tie_word_embeddings ?? false, ropeTheta: rp.rope_theta ?? c.rope_theta,
      rotaryDim: c.head_dim * (rp.partial_rotary_factor ?? 1), conv: [c.cca_time0, c.cca_time1], routerH: c.router_hidden_size,
      diffusion: d ? { block: d.block_size, rank: d.markov_rank } : null,
      moe: { E: c.num_experts, k: c.num_experts_per_tok, I: c.moe_intermediate_size, sharedI: 0, sharedN: 0, sharedGate: false, router: "softmax", normTopk: null, nGroup: null, topkGroup: null, scale: null, auxCoef: null, correctionBias: true } };
  },
  build(s) {
    const x = ["B", "T", s.H], d = s.diffusion;
    const merge = P => op("Residual：各乘 scale 加 bias 後相加", { kind: "ew", shape: x, sub: "residual 和這一步的輸出都逐通道調整",
      w: ["hidden_states_scale", "hidden_states_bias", "residual_scale", "residual_bias"].map(n => [`${P}.${n}`, [s.H]]) });
    return root(op("input_ids", { kind: "io", shape: ["B", "T"] }), embedding(s, x, "model.embed_tokens.weight"),
      op("× scale + bias", { kind: "ew", shape: x, w: [["model.input_hidden_states_scale", [s.H]], ["model.input_hidden_states_bias", [s.H]]] }),
      layerStack(Array.from({ length: s.L }, (_, i) => i ? "next" : "first"), (type, start, count, i) => {
        const P = `model.layers.${i}`;
        return grp("Decoder Layer", { kind: "layer", shape: x, repeat: count, rvar: "i", sub: type === "first" ? "第 1 層：沒有前一層的 router 狀態" : "" }, [
          normGrp(s, "RMSNorm", P + ".input_layernorm", x), cca(s, x, P + ".self_attn"), merge(P + ".post_attention_residual_scale"),
          normGrp(s, "RMSNorm", P + ".post_attention_layernorm", x), moe(s, x, P + ".mlp", type === "first"), merge(P + ".post_mlp_residual_scale")]);
      }, { x }), normGrp(s, "Final RMSNorm", "model.norm", x),
      d ? par([{ label: "自回歸", c: [lmHead(s, x)] }, { label: "Diffusion", c: [
        op("Diffusion 輸出層", { kind: "emb", shape: ["B", d.block, s.V], sub: `一次預測一塊 ${d.block} 個 token`, w: [["diffusion_output_layer.weight", [s.V, s.H]]] }),
        op("+ Markov head", { kind: "mm", shape: ["B", d.block, s.V], sub: `依前一個 token 修正分數，rank ${d.rank}`, w: [["diffusion_markov_head.w1", [s.V, d.rank]], ["diffusion_markov_head.w2", [d.rank, s.V]]] })] }]) : lmHead(s, x),
      op("logits", { kind: "io", shape: ["B", "T", s.V] }));
  },
  kv: s => makeKv([{ name: "CCA", layers: s.L, elems: 2 * s.nkv * s.hd, what: "K + V" }], [{ name: "CCA 卷積", layers: s.L, bytes: 2 * (2 * (s.nh + s.nkv) * s.hd + s.nkv * s.hd / 2), what: "前一個 token 的 Q、K 和 V" }], { full: 4 * s.L * s.nh * s.hd }),
  keyPoints: s => ({ infer: [k("cost", `MoE 每個 token 只用 ${s.moe.E} 個 expert 裡的 1 個。`), k("mem", `CCA 只有 ${s.nkv} 個 KV head（${s.nh} 個 Q head），每層另外記住前一個 token 的卷積狀態。`),
    ...(s.diffusion ? [k("use", `Diffusion 模式一次 forward 填 ${s.diffusion.block} 個 token，再用 rank ${s.diffusion.rank} 的 Markov head 讓相鄰 token 互相配合。`)] : [])],
  train: [k("stable", "Residual 和分支輸出各有逐通道的 scale 和 bias，由模型學要保留多少。"), k("obj", "Router 用平衡偏差控制每個 expert 被選到的比例。")] }),
};
