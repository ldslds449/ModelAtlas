import { makeKv } from "../lib/kvcache.js";
/* Qwen3-Next / 3.5（含 3.6、3.8）：pre-norm residual，混合 GDN 與 gated attention。 */
import decoder from "./decoder.js";
import { q4Norm, q4Gdn, q4Attn, q4Ffn } from "./qwen4.js";
import { root, op, grp, res } from "../lib/graph/ir.js";
import { embedding, lmHead, layerStack, moeGrp } from "../lib/graph/blocks.js";
import { fmtBytes } from "../lib/format.js";
import { k } from "../lib/keypointTopics.js";

export default {
  id: "qwen-hybrid",
  name: "Qwen（Gated DeltaNet + Gated Attention）",
  match: mt => /^qwen3_5|^qwen3_next$|^quokka$/.test(mt),
  spec(c, cfg, ctx) {
    const s = decoder.spec(c, cfg, { ...ctx, mt: c.num_experts ? "qwen3_moe" : "qwen3" });
    if (s.moe) { s.moe.sharedGate = true; s.moe.separate = !!c.separate_experts; }   // 模型檔補的欄位：checkpoint 的 expert 有沒有疊在一起，config 看不出來
    const rp = c.rope_parameters || c.rope_scaling || {};
    // MOBIUS-1 Flash：decision_config.json 的 recurrence.blocks，每一段用同一組權重跑幾輪，每輪只往前走 step 的距離
    const rec = cfg.decision_config?.recurrence;
    const loop = rec?.blocks?.length ? { core_start: rec.blocks[0][0], core_end: rec.blocks.at(-1)[1], num_passes: rec.steps.length, blocks: rec.blocks, step: rec.steps[0] } : null;
    if (loop && (rec.steps.some(v => v !== loop.step) || rec.blocks.some((b, i) => i && b[0] !== rec.blocks[i - 1][1]))) ctx.warnings.push("循環區段不相連，或每輪的步長不同，圖上只用第一輪的步長表示。");
    return { ...s, loop, zeroCentered: true, attnBias: !!c.attention_bias, outGate: "silu", fusedGdn: ctx.mt === "qwen3_next",
      rotaryDim: Math.round(s.hd * (rp.partial_rotary_factor ?? c.partial_rotary_factor ?? 1)),
      lin: { nk: c.linear_num_key_heads, nv: c.linear_num_value_heads, dk: c.linear_key_head_dim, dv: c.linear_value_head_dim, conv: c.linear_conv_kernel_dim },
      layerTypes: c.layer_types || Array.from({ length: s.L }, (_, i) => (i + 1) % (c.full_attention_interval ?? 4) ? "linear_attention" : "full_attention"),
      relay: c.relay_after_layer ?? null,
      mtp: c.mtp_num_hidden_layers ?? 0 };
  },
  build(s) {
    const x = ["B", "T", s.H];
    const relay = s.relay != null && op("Relay", { kind: "mm", shape: x, sub: `Linear ${s.H} → ${s.H} + bias · FP32 · 接在第 ${s.relay + 1} 層後面`,
      w: [["model.relay.weight", [s.H, s.H]], ["model.relay.bias", [s.H]]] });
    const types = s.layerTypes.map((t, i) => `${t}|${s.ffnTypes?.[i] || (s.moe ? "moe" : "dense")}`);
    const makeLayer = (key, start, count, idx) => {
        const [type, ffn] = key.split("|"), P = `model.layers.${idx}`, linear = type === "linear_attention";
        return grp(linear ? "GDN Layer" : "Attention Layer", { kind: "layer", shape: x, repeat: count > 1 ? count : undefined, rvar: "i", sub: `第 ${start + 1} 層起` }, [
          res(q4Norm("RMSNorm", P + ".input_layernorm", s.H, x), linear ? q4Gdn(s, P + ".linear_attn", x) : q4Attn(s, P + ".self_attn", x)),
          res(q4Norm("RMSNorm", P + ".post_attention_layernorm", s.H, x), s.fusedGdn && ffn === "moe" ? moeGrp(s, x, P + ".mlp") : q4Ffn(ffn === "dense" ? { ...s, moe: null } : s, P + ".mlp", x)),
          relay && start === s.relay && relay]);
    };
    const part = (a, b) => a < b ? layerStack(types.slice(a, b), makeLayer, { x, offset: a }) : [];
    const stack = s.loop ? [...part(0, s.loop.core_start),
      ...s.loop.blocks.map(([a, b]) => grp("循環核心", { kind: "layer", shape: x, badge: `重用 ${s.loop.num_passes} 輪`, sub: `第 ${a + 1}～${b} 層 · 每一輪用同一組權重，各輪有自己的 KV 和 GDN 狀態` }, [
        ...part(a, b), op(`x + ${s.loop.step} · (F(x) − x)`, { kind: "ew", shape: x, sub: "F = 這幾層；只往它們的輸出走一部分，再跑下一輪" })])),
      ...part(s.loop.core_end, s.L)]
      : layerStack(types, makeLayer, { x, special: new Set(relay ? [s.relay] : []) });
    return root(op("input_ids", { kind: "io", shape: ["B", "T"] }), embedding(s, x, "model.embed_tokens.weight"),
      stack, q4Norm("Final RMSNorm", "model.norm", s.H, x), lmHead(s, x),
      op("logits", { kind: "io", shape: ["B", "T", s.V] }),
      s.mtp && op(`MTP 模組 × ${s.mtp}`, { kind: "io", sub: "額外預測目標，權重不計入主模型" }));
  },
  kv(s) {
    const La = s.layerTypes.filter(t => t !== "linear_attention").length, Lg = s.L - La, l = s.lin;
    const again = linear => s.loop ? (s.loop.num_passes - 1) * s.layerTypes.slice(s.loop.core_start, s.loop.core_end).filter(t => (t === "linear_attention") === linear).length : 0;
    const kvElems = 2 * s.nkv * s.hd, state = l.nv * l.dk * l.dv * 4 + (2 * l.nk * l.dk + l.nv * l.dv) * l.conv * 2;
    return makeKv([{ name: "Gated Attention", layers: La, elems: kvElems, what: "K + V" }, { name: "Gated Attention（第 2 輪起）", layers: again(false), elems: kvElems, what: "K + V" }], [
      { name: "GDN", layers: Lg, bytes: state, what: "FP32 遞迴矩陣 + BF16 卷積" }, { name: "GDN（第 2 輪起）", layers: again(true), bytes: state, what: "FP32 遞迴矩陣 + BF16 卷積" },
    ], { full: 4 * s.L * s.nkv * s.hd, La, Lg });
  },
  sections(s, { yes, attnKind, ffn }) {
    const l = s.lin;
    return [["架構", [["模型類別", s.arch], ["model_type", s.cfgType], ["層數", s.L],
      ...(s.loop ? [["循環", `${s.loop.blocks.map(([a, b]) => `第 ${a + 1}～${b} 層`).join("、")}，各跑 ${s.loop.num_passes} 輪，每輪走 ${s.loop.step}`]] : []), ["hidden", s.H], ["vocab", s.V], ["最長位置", s.maxPos], ["共用 embedding", yes(s.tie)]]],
      ["序列混合", [["Attention", `${attnKind(s.nh, s.nkv)} · ${s.nh} Q / ${s.nkv} KV · head_dim ${s.hd}`],
        ["Gated DeltaNet", `${l.nk} K / ${l.nv} V heads · ${l.dk}/${l.dv} 維 · conv ${l.conv}`],
        ["RoPE", `θ = ${s.ropeTheta} · 旋轉前 ${s.rotaryDim} 維${s.mrope ? " · M-RoPE " + s.mrope.section.join("/") : ""}`],
        ["輸出 gate", "Attention：sigmoid；GDN：SiLU"]]], ["FFN", ffn],
      ["Norm", [["類型", "zero-centered RMSNorm（× (1 + w)）"], ["ε", s.eps], ["位置", "pre-norm residual"]]]];
  },
  keyPoints(s, { kv }) {
    const n = s.loop ? s.loop.core_end - s.loop.core_start : 0, run = s.loop ? s.L + n * (s.loop.num_passes - 1) : s.L;
    return { infer: [...(s.loop ? [k("arch", `Loop Transformer：checkpoint 有 ${s.L} 層，其中 ${s.loop.blocks.length} 段共 ${n} 層各跑 ${s.loop.num_passes} 輪，實際執行 ${run} 層。每一輪只往這段的輸出走 ${s.loop.step}，權重不變多。`),
        k("mem", `每一輪都有自己的 KV 和 GDN 狀態，循環的 ${n} 層要各存 ${s.loop.num_passes} 份。`)] : []), ...(s.relay != null ? [`第 ${s.relay + 1} 層後面有一個 relay：用 FP32 的線性層（${s.H} × ${s.H} + bias）轉換整個 hidden state，再交給後面 ${s.L - s.relay - 1} 層。`] : []),
      `${kv.Lg} 層 Gated DeltaNet 使用固定狀態，${kv.La} 層 Gated Attention 使用 KV cache（每 token ${fmtBytes(kv.perTok)}）。`,
      `GDN 狀態約 ${fmtBytes(kv.stateTotal)}（遞迴矩陣 FP32、卷積 BF16），不隨 context 長度成長。`,
      ...(s.moe ? [`MoE：每 token 選 ${s.moe.k} / ${s.moe.E} 個 expert，另有 shared expert。`] : [])],
    train: ["Pre-norm residual；RMSNorm 使用 zero-centered 權重（1 + w）。", "Global Attention 有 QK-Norm、partial RoPE 與 sigmoid output gate；GDN 用 SiLU output gate。"] };
  },
};
