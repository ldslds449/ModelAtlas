/*
 * Arcee 的 AFMoE：Trinity、Neo-Lite（afmoe）和 Neo-Flash（loopedafmoe2）。
 * 依 Transformers 的 modeling_afmoe.py、Neo-Flash-Base repo 的 modeling_loopedafmoe.py 和 safetensors header：
 *   - 每 N 層有 1 層全域 attention：沒有位置編碼；其他層是 sliding window + RoPE
 *   - 每個子層前後都有 RMSNorm（sandwich norm），attention 輸出再乘一個 sigmoid gate
 *   - AFMoE 2 的全域層依位置調整 query 尺度：每個 head 的 scale × log(n) + bias，n 是看得到的 token 數
 *   - 循環：第 loop_start～loop_end 層跑 loop_passes 輪，每輪結束用 β 把輸出混回這一輪的輸入；每輪有自己的 KV
 *   - expert 的權重有兩種存法：疊成一個 tensor（Neo-Lite），或每個 expert 分開存（Trinity、Neo-Flash，config 有 auto_map）
 */
import { grp, op, res, root } from "../lib/graph/ir.js";
import { attnGrp, embedding, gatedMlp, layerStack, lmHead, moeGrp, normGrp } from "../lib/graph/blocks.js";
import { makeKv } from "../lib/kvcache.js";
import { k } from "../lib/keypointTopics.js";

const isLocal = t => t === "sliding_attention";
/** 每種 attention 實際執行幾層（循環的層每一輪都算） */
const visits = (s, local) => s.layerTypes.reduce((n, t, i) => n + (isLocal(t) !== local ? 0
  : s.loop && i >= s.loop.core_start && i < s.loop.core_end ? s.loop.num_passes : 1), 0);
const range = (a, b) => `第 ${a + 1}～${b} 層`;

export default {
  id: "afmoe",
  name: "AFMoE",
  modelTypes: ["afmoe", "loopedafmoe", "loopedafmoe2"],
  spec(c, cfg, { mt }) {
    const L = c.num_hidden_layers, every = c.global_attn_every_n_layers ?? 4, looped = mt !== "afmoe", v2 = mt === "loopedafmoe2";
    const core = Math.floor(L / 2), a = c.loop_start ?? Math.floor((L - core) / 2), dense = c.num_dense_layers ?? 1;
    return { H: c.hidden_size, L, I: c.intermediate_size, V: c.vocab_size, nh: c.num_attention_heads, nkv: c.num_key_value_heads ?? c.num_attention_heads,
      hd: c.head_dim ?? c.hidden_size / c.num_attention_heads, maxPos: c.max_position_embeddings, norm: "rms", eps: c.rms_norm_eps, act: c.hidden_act, tie: c.tie_word_embeddings ?? false,
      qkNorm: true, sandwich: true, mup: !!c.mup_enabled, attnBias: !!c.attention_bias, sliding: c.sliding_window, ropeTheta: c.rope_parameters?.rope_theta ?? c.rope_theta,
      queryScale: c.ml4_softmax_scaling ?? v2,
      layerTypes: c.layer_types ?? Array.from({ length: L }, (_, i) => (i + 1) % every ? "sliding_attention" : "full_attention"),
      ffnTypes: Array.from({ length: L }, (_, i) => i < dense ? "dense" : "moe"),
      loop: looped ? { core_start: a, core_end: c.loop_end ?? a + core, num_passes: c.loop_eval_passes ?? c.loop_passes ?? 3, gate: !!c.loop_gate && c.loop_gate !== "none" } : undefined,
      moe: { E: c.num_experts, k: c.num_experts_per_tok, I: c.moe_intermediate_size, sharedI: c.moe_intermediate_size * c.num_shared_experts, sharedN: c.num_shared_experts,
        sharedName: ".shared_experts", sharedGate: false, router: "sigmoid", routerPath: ".router.gate", normTopk: c.route_norm ?? true, nGroup: null, topkGroup: null, scale: c.route_scale, auxCoef: null,
        correctionBias: true, correctionPath: ".expert_bias", stacked: !looped && !cfg.auto_map } };
  },
  build(s) {
    const x = ["B", "T", s.H], names = { q: "q_proj", k: "k_proj", v: "v_proj", o: "o_proj" };
    const layer = (key, start, count, index) => {
      const [type, ffn] = key.split("|"), local = isLocal(type), P = `model.layers.${index}`, t = { ...s, sliding: local ? s.sliding : null };
      return grp(`Decoder Layer（${local ? "local" : "global"}）`, { kind: "layer", shape: x, repeat: count > 1 ? count : undefined, rvar: "i", sub: count === 1 ? `第 ${start + 1} 層` : undefined }, [
        res(normGrp(s, "RMSNorm", P + ".input_layernorm", x),
          attnGrp(t, x, { P: P + ".self_attn", names, causal: true, rope: local, queryScale: s.queryScale && !local, attnGate: s.nh * s.hd, bias: { qkv: s.attnBias, o: s.attnBias } }),
          normGrp(s, "RMSNorm", P + ".post_attention_layernorm", x)),
        res(normGrp(s, "RMSNorm", P + ".pre_mlp_layernorm", x), ffn === "dense" ? gatedMlp(s, x, P + ".mlp", s.I) : moeGrp(s, x, P + ".mlp"),
          normGrp(s, "RMSNorm", P + ".post_mlp_layernorm", x)),
      ]);
    };
    const part = (from, to) => layerStack(s.layerTypes.slice(from, to).map((t, i) => `${t}|${s.ffnTypes[from + i]}`), layer, { x, offset: from });
    const { core_start: a, core_end: b, num_passes: K, gate } = s.loop ?? {};
    const once = (label, from, to) => to > from && grp(label, { kind: "layer", shape: x, badge: `${to - from} 層`, sub: `${range(from, to)}，只跑一次` }, part(from, to));
    const stack = s.loop ? [
      once("前段", 0, a),
      grp("循環核心", { kind: "layer", shape: x, badge: `重用 ${K} 輪`, sub: `${range(a, b)}，各輪用同一組權重，各有自己的 KV` }, [
        ...part(a, b),
        gate && op("β = sigmoid(gate(RMSNorm(x)))", { kind: "ew", shape: ["B", "T", 1], sub: "x 是這一輪的輸入，每個 token 一個值；RMSNorm 沒有權重。gate 有 3 組：第一輪、中間、最後一輪",
          w: [["model.loop_gate.weight", [3, 1, s.H]], ["model.loop_gate.bias", [3, 1]]] }),
        gate && op("x + β (h − x)", { kind: "ew", shape: x, sub: "這一輪的輸出 h 依 β 混回這一輪的輸入 x，再進下一輪" }),
      ]),
      once("後段", b, s.L),
    ] : part(0, s.L);
    return root(
      op("input_ids", { kind: "io", shape: ["B", "T"] }),
      embedding(s, x, "model.embed_tokens.weight"),
      s.mup && op(`× √${s.H}`, { kind: "ew", shape: x, sub: "embedding 縮放" }),
      stack,
      normGrp(s, "Final RMSNorm", "model.norm", x),
      lmHead(s, x),
      op("logits", { kind: "io", shape: ["B", "T", s.V] }));
  },
  kv(s) {
    const elems = 2 * s.nkv * s.hd, what = `2（K 和 V）× ${s.nkv} 個 KV head × head_dim ${s.hd}`, each = s.loop ? "（每輪各算一次）" : "";
    return makeKv([
      { name: `全域層${each}`, layers: visits(s, false), elems, what },
      { name: `Sliding window 層${each}`, layers: visits(s, true), elems, what, window: s.sliding },
    ], [], { full: 2 * (visits(s, true) + visits(s, false)) * s.nh * s.hd * 2 });
  },
  keyPoints(s) {
    const g = visits(s, false), run = g + visits(s, true), { core_start: a, core_end: b, num_passes: K, gate } = s.loop ?? {};
    return { infer: [
      s.loop && k("arch", `Looped Transformer：checkpoint 有 ${s.L} 層，中間 ${b - a} 層用同一組權重跑 ${K} 輪，實際執行 ${run} 層。權重不變多，計算量變多。`),
      s.loop && k("mem", `每一輪都有自己的 KV，所以循環的 ${b - a} 層要各存 ${K} 份。`),
      k("mem", `實際執行的 ${run} 層裡只有 ${g} 層看全部前文，其他層只留最近 ${s.sliding} 個 token 的 KV。`),
      k("cost", `MoE：每個 token 從 ${s.moe.E} 個 expert 選 ${s.moe.k} 個，加 ${s.moe.sharedN} 個 shared expert；前 ${s.ffnTypes.filter(t => t === "dense").length} 層是 dense FFN。`),
      k("ctx", `全域層沒有位置編碼，sliding window 層用 RoPE（θ = ${s.ropeTheta}）。最長 ${s.maxPos.toLocaleString()} 個 token。`),
      s.queryScale && k("ctx", "全域層依位置調整 query 的大小，每個 head 自己學倍率，看得到的 token 變多時 attention 不會被稀釋。"),
    ].filter(Boolean), train: [
      gate && k("stable", "每輪結束時，每個 token 用一個 0 到 1 的 β 決定要接受多少新結果；β 接近 0 時這個 token 幾乎保持原樣。"),
      k("stable", "每個子層前後都有 RMSNorm（sandwich norm），Q、K 也各做一次 RMSNorm，控制數值大小。"),
      k("obj", "Router 用 sigmoid，偏差只影響選哪些 expert，不影響 expert 的權重。"),
      k("arch", "attention 的輸出會乘上一個 sigmoid gate，模型可以決定這一層的結果要放多少進 residual。"),
    ].filter(Boolean) };
  },
  dims: s => [["hidden", s.H], ["層數", s.L], s.loop && ["實際執行", `${visits(s, true) + visits(s, false)} 層`], ["heads", `${s.nh} Q / ${s.nkv} KV`], ["head_dim", s.hd], ["experts", `${s.moe.E} 選 ${s.moe.k}`], ["vocab", s.V]].filter(Boolean),
  sections: (s, { yes, ffn }) => [
    s.loop && ["循環", [["前段", range(0, s.loop.core_start)], ["循環核心", `${range(s.loop.core_start, s.loop.core_end)}，共 ${s.loop.num_passes} 輪`], ["後段", range(s.loop.core_end, s.L)], ["每輪的 gate", yes(s.loop.gate)]]],
    ["架構", [["模型類別", s.arch], ["層數", s.L], ["hidden", s.H], ["vocab", s.V], ["最長位置", s.maxPos], ["共用 embedding", yes(s.tie)]]],
    ["Attention", [["heads", `${s.nh} Q / ${s.nkv} KV · head_dim ${s.hd}`], ["Sliding window 層", `視窗 ${s.sliding} · RoPE（θ = ${s.ropeTheta}）`], ["全域層", s.queryScale ? "NoPE · 依位置調整 query 尺度" : "NoPE"], ["輸出 gate", "sigmoid"]]],
    ["FFN", ffn],
  ].filter(Boolean),
};
