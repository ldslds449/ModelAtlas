/*
 * Amazon Ergo（model_type = ergo）。Hub 上沒有 modeling 程式，結構依 safetensors header 和 SGLang / vLLM 的部署文件：
 *   - 64 層；每 4 層裡 3 層是 512-token sliding window（GPT-J 交錯式 RoPE），第 4 層是 global、不加位置編碼（NoPE）
 *   - GQA 64 Q / 8 KV heads，QKV 合併成 wqkv，Q / K 各有 per-head RMSNorm
 *   - sandwich norm：attention / FFN 前後各一個 RMSNorm，分支輸出再乘一個逐通道的 residual scale
 *   - FFN 都是不分 gate 的 ReLU²：第 1 層 dense，其餘 63 層 MoE（256 選 8 + 1 個 shared expert），
 *     每個 expert 的輸出先各自做 RMSNorm 再加權相加；router 是 sigmoid + 只用於選擇的 bias（DeepSeek 式），routed 輸出 × 2.83
 *   - 權重名稱沒有 model. 前綴（tok_embeddings、layers.{i}、norm、output）；router 權重存成 [in, out]（gate_kernel）
 */
import { makeKv } from "../lib/kvcache.js";
import { grp, op, par, res, root } from "../lib/graph/ir.js";
import { actName, attnGrp, layerStack, lin, mlp2, normGrp } from "../lib/graph/blocks.js";
import { k } from "../lib/keypointTopics.js";

function moeBlock(s, x, P) {
  const [B, T, H] = x, m = s.moe, routed = [B, T, m.k], act = actName(s.act);
  return grp("MoE", { kind: "mlp", shape: x, sub: `${m.E} experts · 每個 token 用 top-${m.k} · 加 1 個 shared expert` }, [
    op("router", { kind: "mm", shape: [B, T, m.E], sub: `Linear ${H} → ${m.E}（權重存成 [in, out]）`, w: [[P + ".gate_kernel", [H, m.E]]] }),
    op("sigmoid → top-k", { kind: "sm", shape: routed, sub: `選出 ${m.k} 個 expert 和權重；偏差只用於選擇 expert`, w: [[P + ".router_bias", [m.E]]] }),
    par([
      { label: "ROUTED", c: [
        op("up_proj", { kind: "mm", shape: [...routed, m.I], sub: `${H} → ${m.I}`, w: [[P + ".up_proj", s.packed ? [m.E, m.I, H] : [m.E, H, m.I]]] }),
        op(act, { kind: "ew", shape: [...routed, m.I], sub: "max(0, x)²，不分 gate" }),
        op("down_proj", { kind: "mm", shape: [...routed, H], sub: `${m.I} → ${H}`, w: [[P + ".down_proj", s.packed ? [m.E, H, m.I] : [m.E, m.I, H]]] }),
        op("Expert 輸出 RMSNorm", { kind: "norm", shape: [...routed, H], sub: "每個 expert 各有自己的 scale", w: [[P + ".expert_output_norm.scale", [m.E, H]]] }),
        op("加權相加", { kind: "ew", shape: x, sub: `top-${m.k} 輸出 × router 權重 × ${+m.scale.toFixed(3)}` }),
      ] },
      { label: "SHARED", c: [
        lin("shared_up_proj", P + ".shared_up", H, m.sharedI, x, false),
        op(act, { kind: "ew", shape: [B, T, m.sharedI] }),
        lin("shared_down_proj", P + ".shared_down", m.sharedI, H, [B, T, m.sharedI], false),
        op("Shared 輸出 RMSNorm", { kind: "norm", shape: x, w: [[P + ".shared_expert_output_norm.scale", [H]]] }),
      ] },
    ]),
    op("相加", { kind: "ew", shape: x, sub: "routed + shared" }),
  ]);
}
/* lin() 的權重名稱會加 .weight，Ergo 的 shared expert 沒有 */
const bare = node => { node.w = node.w.map(([p, sh]) => [p.replace(/_(up|down)\.weight$/, "_$1_proj"), sh]); return node; };

export default {
  id: "ergo",
  name: "Amazon Ergo",
  modelTypes: ["ergo"],
  spec(c, cfg, { warnings }) {
    const L = c.num_hidden_layers, every = c.global_attention_every_n_layers ?? 4, dense = c.num_dense_blocks ?? 0;
    if (c.global_attention_every_n_layers == null) warnings.push("config 沒有 global_attention_every_n_layers，以每 4 層 1 層 global 畫。");
    return {
      H: c.hidden_size, L, V: c.vocab_size, nh: c.num_attention_heads, nkv: c.num_key_value_heads, hd: c.head_dim,
      packed: !!c.quantization_config,   // MXFP4 版的 expert 權重是 [E, out, in]，BF16 版是 [E, in, out]
      I: c.first_dense_intermediate_size, maxPos: c.max_position_embeddings, act: "relu2",
      norm: "rms", eps: c.rms_norm_eps, qkNorm: true, sandwich: true, tie: c.tie_word_embeddings ?? false,
      ropeTheta: c.rope_theta, ropeSub: `GPT-J 交錯式 · θ = ${c.rope_theta}`, sliding: c.local_attention_window,
      // 每 4 層的第 4 層是 global（層號 3、7、…、63）
      layerTypes: Array.from({ length: L }, (_, i) => (i + 1) % every ? "sliding_attention" : "no_rope"),
      ffnTypes: Array.from({ length: L }, (_, i) => i < dense ? "dense" : "moe"),
      moe: { E: c.num_experts, k: c.num_experts_per_tok, I: c.moe_intermediate_size, sharedI: c.shared_intermediate_size, sharedN: 1,
        sharedGate: false, router: "sigmoid", normTopk: null, nGroup: null, topkGroup: null,
        scale: c.moe_routed_scaling_factor, auxCoef: null, correctionBias: true, expertNorm: !!c.moe_expert_output_rms_norm },
    };
  },
  build(s) {
    const x = ["B", "T", s.H];
    const layer = (key, start, count, index) => {
      const [type, ffn] = key.split("|"), local = type === "sliding_attention", P = `layers.${index}`;
      const branch = (pre, body, post, scale) => res(normGrp(s, "Pre RMSNorm", `${P}.${pre}`, x), ...body,
        normGrp(s, "Post RMSNorm", `${P}.${post}`, x),
        op("× residual scale", { kind: "ew", shape: x, sub: "逐通道的 gate，再加回 residual", w: [[`${P}.${scale}.scale`, [s.H]]] }));
      return grp(local ? "Decoder Layer（local）" : "Decoder Layer（global）", { kind: "layer", shape: x, repeat: count, rvar: "i",
        sub: local ? `sliding window ${s.sliding} · RoPE` : "看全部 token · NoPE" }, [
        branch("attention_norm", [attnGrp({ ...s, sliding: local ? s.sliding : null }, x, {
          P: `${P}.attention`, names: { q: "q", k: "k", v: "v", o: "wo" }, fused: "wqkv", rope: local, causal: true,
          bias: { qkv: false, o: false }, title: local ? undefined : "NoPE Self-Attention" })], "post_attention_norm", "post_attention_residual"),
        branch("ffn_norm", [ffn === "dense"
          ? mlp2(s, x, { up: "up", down: "down", P: `${P}.feed_forward`, I: s.I, bias: false })
          : moeBlock(s, x, `${P}.feed_forward`)], "post_ffn_norm", "post_ffn_residual"),
      ]);
    };
    const graph = root(
      op("input_ids", { kind: "io", shape: ["B", "T"] }),
      op("Token Embedding", { kind: "emb", shape: x, sub: `${s.V} × ${s.H} · FP32`, w: [["tok_embeddings.weight", [s.V, s.H]]] }),
      layerStack(s.layerTypes.map((t, i) => `${t}|${s.ffnTypes[i]}`), layer, { prefix: "layers", x }),
      normGrp(s, "Final RMSNorm", "norm", x),
      op("LM Head", { kind: "emb", shape: ["B", "T", s.V], sub: `Linear ${s.H} → ${s.V}`, w: [["output.weight", [s.V, s.H]]] }),
      op("logits", { kind: "io", shape: ["B", "T", s.V] }));
    const visit = n => { if (n.w?.some(([p]) => /\.shared_(up|down)\.weight$/.test(p))) bare(n); (n.c || []).forEach(visit); (n.b || []).forEach(b => b.c.forEach(visit)); };
    visit(graph);
    return graph;
  },
  kv(s) {
    const local = s.layerTypes.filter(t => t === "sliding_attention").length, global = s.L - local;
    return makeKv([
      { name: "Sliding window", layers: local, elems: 2 * s.nkv * s.hd, what: "K + V", window: s.sliding },
      { name: "Global attention（NoPE）", layers: global, elems: 2 * s.nkv * s.hd, what: "K + V" },
    ], [], { full: 4 * s.nh * s.hd * s.L });
  },
  keyPoints: s => ({
    infer: [
      k("mem", `只有 ${s.layerTypes.filter(t => t !== "sliding_attention").length} 層 global attention 要存完整的 KV cache，其他 ${s.layerTypes.filter(t => t === "sliding_attention").length} 層最多存 ${s.sliding} 個 token。`),
      k("ctx", `sliding window 層用 RoPE，global 層不加位置編碼（NoPE），context 可到 ${s.maxPos.toLocaleString()} token。`),
      k("arch", "Expert 是不分 gate 的 ReLU² MLP；每個 expert 的輸出先各自做 RMSNorm，再乘 router 權重相加。"),
    ],
    train: [
      k("stable", "Sandwich norm 加上逐通道的 residual scale，residual stream 保持 FP32。"),
      k("obj", "Router 是 sigmoid 加偏差（DeepSeek 式無輔助 loss 的負載平衡），偏差只用於選擇 expert。"),
    ],
  }),
};
