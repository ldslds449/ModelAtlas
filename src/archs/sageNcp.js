/*
 * 上海 AI Lab Sage-NCP（sage_ncp）：Next Concept Prediction。依官方 modeling_sage_ncp.py 和 safetensors header：
 *   - 三個 stack：encoder（每個 token）→ 每 chunk_size 個 token 平均成 1 個 concept → predictor（只處理 concept）→ decoder（每個 token）
 *   - predictor 的輸出經過多個 codebook 組成「下一個 concept」，延後對齊之後送進 decoder，所以 decoder 只看得到用前面的 token 預測的 concept
 *   - 每 4 層是 3 層 Gated DeltaNet + 1 層 MLA
 *   - MUDD 路由：每層輸出後，用 router 從前面幾層混出 4 條 stream，分別當下一層的 Q、K、V 和 residual；
 *     cross route 再加上 encoder / predictor 的狀態
 */
import { grp, op, par, root } from "../lib/graph/ir.js";
import { embedding, layerStack, lin, lmHead, normGrp, ropeGrp } from "../lib/graph/blocks.js";
import { makeKv } from "../lib/kvcache.js";
import { k } from "../lib/keypointTopics.js";

const plain = s => ({ ...s, centeredNorm: false });

function deltaNet(s, x, P) {
  const [B, T, H] = x, g = s.gdn, kw = g.nk * g.dk, vw = g.nv * g.dv, conv = 2 * kw + vw;
  return grp("Gated DeltaNet", { kind: "attn", shape: x, sub: `${g.nk} 個 Q、K head / ${g.nv} 個 V head × ${g.dv}` }, [
    op("in_proj", { kind: "mm", shape: [B, T, 2 * kw + 2 * vw + 2 * g.nv], sub: "Q、gate、β、α 讀 Q stream；K 讀 K stream；V 讀 V stream", w: [[P + ".in_proj.weight", [2 * kw + 2 * vw + 2 * g.nv, H]]] }),
    op("Depthwise causal Conv1d + SiLU", { kind: "mm", shape: [B, T, conv], sub: `Q、K、V 接在一起，kernel ${g.conv}`, w: [[P + ".conv1d.weight", [conv, 1, g.conv]]] }),
    op("正規化 Q、K，依 decay 和 β 更新 delta state", { kind: "mm", shape: [B, T, g.nv, g.dv], sub: "decay = −exp(A) · softplus(α + dt_bias)", w: [[P + ".A_log", [g.nv]], [P + ".dt_bias", [g.nv]]] }),
    normGrp(s, "RMSNorm", P + ".out_norm", [B, T, g.nv, g.dv]),
    op("⊙ SiLU(gate)", { kind: "ew", shape: [B, T, vw] }),
    lin("out_proj", P + ".out_proj", vw, H, [B, T, vw], false),
  ]);
}

function mla(s, x, P) {
  const [B, T, H] = x, { qRank, kvRank, nope, rotary, value } = s.mla, nh = s.nh, p = plain(s), qk = nope + rotary, scores = [B, nh, T, T];
  return grp("Multi-head Latent Attention", { kind: "attn", shape: x, sub: `${nh} heads · KV latent ${kvRank} · RoPE key ${rotary}` }, [
    par([
      { label: "Q", c: [lin("q_down", P + ".q_down", H, qRank, x, false), normGrp(s, "Q latent RMSNorm", P + ".q_norm", [B, T, qRank]), lin("q_up", P + ".q_up", qRank, nh * qk, [B, T, qRank], false),
        normGrp(p, "q_content_norm (RMSNorm)", P + ".q_content_norm", [B, nh, T, nope]), normGrp(p, "q_pos_norm (RMSNorm)", P + ".q_pos_norm", [B, nh, T, rotary]), ropeGrp(s, [B, nh, T, rotary])] },
      { label: "KV", c: [lin("kv_down", P + ".kv_down", H, kvRank + rotary, x, false), normGrp(s, "KV latent RMSNorm", P + ".kv_norm", [B, T, kvRank]), lin("kv_up", P + ".kv_up", kvRank, nh * (nope + value), [B, T, kvRank], false),
        normGrp(p, "k_content_norm (RMSNorm)", P + ".k_content_norm", [B, nh, T, nope]), normGrp(p, "k_pos_norm (RMSNorm)", P + ".k_pos_norm", [B, 1, T, rotary]), ropeGrp(s, [B, 1, T, rotary])] },
    ]),
    op("Q · Kᵀ", { kind: "mm", shape: scores }), op(`÷ √${qk} + causal mask`, { kind: "ew", shape: scores }), op("softmax", { kind: "sm", shape: scores }),
    op("· V", { kind: "mm", shape: [B, nh, T, value] }), op("合併 attention heads", { kind: "sh", shape: [B, T, nh * value] }),
    lin("out_proj", P + ".out_proj", nh * value, H, [B, T, nh * value], false),
  ]);
}

/* 每個 stack 裡第 i 層（從 0 開始）的 self route 有幾個來源：stack 輸入 + 前面每滿一組的層 + 這一層 */
const sources = (s, i) => 2 + Math.floor(i / s.block);

function selfRoute(s, x, P, n, last) {
  const H = s.H, streams = last ? 1 : 4, width = streams * n;
  return op("MUDD：混合前面幾層", { kind: "ew", shape: last ? x : ["B", x[1], 4, H], sub: `${n} 個來源 → ${last ? "1 條輸出" : "Q、K、V、residual 4 條 stream"}，router 決定比例`,
    w: [[P + ".source_norm.weight", [H]], [P + ".router_norm.weight", [H]], [P + ".post_norm", [streams, H]], [P + ".router_w1.weight", [width, H]], [P + ".router_w2.weight", [streams * n, width]], [P + ".static_weight", [streams, n]]] });
}
function crossRoute(s, x, P, n, from) {
  const H = s.H, w = 4 * n;
  return op(`Cross-MUDD：加入 ${from} 的狀態`, { kind: "ew", shape: ["B", x[1], 4, H], sub: `${n} 個來源，每條 stream 各有一個 tanh gate`, from: [from],
    w: [[P + ".router_norm_weight", [H]], [P + ".source_norm_weight", [H]], [P + ".post_norm_weight", [4, H]], [P + ".router_w1.weight", [w, H]], [P + ".router_w2.weight", [w, w]], [P + ".static_logits", [4, n]], [P + ".gate_param", [4]]] });
}

function stack(s, name, depth, x, title, sub, crosses = [], concept = false) {
  const B = `model.${name}`, H = s.H, streams = ["B", x[1], 4, H];
  const keys = Array.from({ length: depth }, (_, i) => `${i % 4 === 3 ? "mla" : "gdn"}|${sources(s, i)}|${i === depth - 1 ? "last" : ""}`);
  const layer = (key, start, count, idx) => {
    const [type, n, last] = key.split("|"), P = `${B}.layers.${idx}`, A = P + ".attention";
    return grp(type === "mla" ? "MLA Decoder Layer" : "GDN Layer", { kind: "layer", shape: streams, repeat: count > 1 ? count : undefined, rvar: "i", sub: count === 1 ? `${name} 第 ${start + 1} 層` : undefined }, [
      normGrp(s, "RMSNorm（Q、K、V stream 各做一次）", P + ".input_norm", streams),
      type === "mla" ? mla(s, x, A) : deltaNet(s, x, A),
      normGrp(s, "RMSNorm (post-attn)", P + ".self_attn_output_norm", x),
      op("+ residual stream", { kind: "ew", shape: x }),
      { t: "res", c: [normGrp(s, "RMSNorm", P + ".post_norm", x),
        grp("MLP", { kind: "mlp", shape: x, sub: `SwiGLU · ${H} → ${s.I} → ${H}` }, [
          lin("fc1（gate、up 合併）", P + ".fc1", H, 2 * s.I, x, false), op("SiLU(gate) ⊙ up", { kind: "ew", shape: ["B", x[1], s.I] }), lin("fc2", P + ".fc2", s.I, H, ["B", x[1], s.I], false)]),
        normGrp(s, "RMSNorm (post-ffn)", P + ".mlp_output_norm", x)] },
      selfRoute(s, x, `model.mudd.routes.${name}.${idx}`, +n, !!last),
      ...crosses.map(([m, from], g) => crossRoute(s, x, `${B}.cross_route_groups.${g}.${idx}`, m, from)),
      concept && op("+ 預測的 concept", { kind: "ew", shape: streams, sub: "RMSNorm 後逐維縮放，加到 4 條 stream", from: ["預測的 concept"], w: [[`${B}.concept_routes.${idx}.norm.weight`, [H]], [`${B}.concept_routes.${idx}.final_diag`, [H]]] }),
    ]);
  };
  return grp(title, { kind: "layer", shape: x, badge: `${depth} 層`, sub }, [
    ...layerStack(keys, layer, { x: streams, prefix: `${B}.layers` }),
    normGrp(s, "Final RMSNorm", `${B}.final_norm`, x),
  ]);
}

export default {
  id: "sage-ncp",
  name: "Sage-NCP",
  modelTypes: ["sage_ncp"],
  spec(c) {
    const { encoder_layers: enc, predictor_layers: pre, decoder_layers: dec } = c;
    const types = n => Array.from({ length: n }, (_, i) => i % 4 === 3 ? "mla_attention" : "linear_attention");
    return { H: c.hidden_size, L: enc + pre + dec, V: c.vocab_size, I: c.intermediate_size, nh: c.num_attention_heads, nkv: c.num_key_value_heads, hd: c.qk_head_dim + c.qk_pos_emb_head_dim, maxPos: c.max_position_embeddings,
      norm: "rms", centeredNorm: true, eps: c.layernorm_epsilon, act: "silu", tie: c.tie_word_embeddings, ropeTheta: c.rotary_base, ropeType: [c.rope_parameters?.rope_type].find(t => t && t !== "default") ?? null, unused: c.concept_hlm_learnable_target_norm ? [/\.concept_vq_pred_norm\./] : undefined,   // 只有訓練用的 norm
     
      enc, pre, dec, chunk: c.chunk_size, block: c.self_mudd_block_size, crossEnc: c.encoder_cross_num_sources, crossPre: c.predictor_cross_num_sources,
      books: c.num_codebooks, codes: c.codebook_size, layerTypes: [...types(enc), ...types(pre), ...types(dec)],
      mla: { qRank: c.q_lora_rank, kvRank: c.kv_lora_rank, nope: c.qk_head_dim, rotary: c.qk_pos_emb_head_dim, value: c.v_head_dim },
      gdn: { nk: c.linear_num_key_heads, dk: c.linear_key_head_dim, nv: c.linear_num_value_heads, dv: c.linear_value_head_dim, conv: c.linear_conv_kernel_dim } };
  },
  build(s) {
    const x = ["B", "T", s.H], z = ["B", `T/${s.chunk}`, s.H], bw = s.H / s.books;
    return root(
      op("input_ids", { kind: "io", shape: ["B", "T"] }),
      embedding(s, x, "model.embed_tokens.weight"),
      stack(s, "encoder", s.enc, x, "Token Encoder", "每個 token 一個位置"),
      op(`每 ${s.chunk} 個 token 平均成 1 個 concept`, { kind: "ew", shape: z }),
      stack(s, "predictor", s.pre, z, "Concept Predictor", `只處理 concept，位置數是 token 的 1/${s.chunk}`, [[s.crossEnc, "encoder"]]),
      grp("預測下一個 concept", { kind: "mlp", shape: z, sub: `${s.books} 個 codebook，每個 ${s.codes} 個 ${bw} 維向量` }, [
        op("prediction_heads", { kind: "mm", shape: ["B", `T/${s.chunk}`, s.books, s.codes], sub: `${s.books} 個 Linear ${s.H} → ${s.codes} + bias`,
          w: Array.from({ length: s.books }, (_, i) => [[`model.prediction_heads.${i}.weight`, [s.codes, s.H]], [`model.prediction_heads.${i}.bias`, [s.codes]]]).flat() }),
        op("× codebook 後接起來", { kind: "mm", shape: z, sub: "直接用分數當權重相加，沒有 softmax", w: Array.from({ length: s.books }, (_, i) => [`model.codebooks.${i}`, [s.codes, bw]]) }),
      ]),
      op("延後對齊到 token", { kind: "sh", shape: x, sub: `第 n 組 ${s.chunk} 個 token 讀完後，才能用它預測的 concept；最前面沒有 concept 的位置補 0` }),
      op("encoder 輸出 + α × concept", { kind: "ew", shape: x, sub: "兩邊各先做一次 RMSNorm", from: ["Token Encoder 的輸出"], w: [["model.fusion_encoder_norm.weight", [s.H]], ["model.fusion_repeated_norm.weight", [s.H]], ["model.fusion_alpha", []]] }),
      stack(s, "decoder", s.dec, x, "Token Decoder", "看著預測的 concept，一次產生一個 token", [[s.crossEnc, "encoder"], [s.crossPre, "predictor"]], true),
      lmHead(s, x),
      op("logits", { kind: "io", shape: ["B", "T", s.V] }));
  },
  runs: (s, name) => /^model\.(predictor|mudd\.routes\.predictor|prediction_heads|codebooks)\./.test(name) ? 1 / s.chunk : 1,
  kv(s) {
    const latent = s.mla.kvRank + s.mla.rotary, n = d => Math.floor(d / 4), g = s.gdn, gdn = s.layerTypes.filter(t => t === "linear_attention").length;
    return makeKv([
      { name: "MLA（encoder、decoder）", layers: n(s.enc) + n(s.dec), elems: latent, what: `壓縮 KV ${s.mla.kvRank} + 位置 key ${s.mla.rotary}` },
      { name: "MLA（predictor）", layers: n(s.pre), elems: latent / s.chunk, what: `每 ${s.chunk} 個 token 才有一份` },
    ], [{ name: "Gated DeltaNet", layers: gdn, bytes: g.nv * g.dk * g.dv * 4 + (2 * g.nk * g.dk + g.nv * g.dv) * (g.conv - 1) * 2, what: "FP32 遞迴矩陣 + BF16 卷積" }]);
  },
  keyPoints(s) {
    const lin = s.layerTypes.filter(t => t === "linear_attention").length;
    return { infer: [
      k("cost", `中間 ${s.pre} 層 predictor 每 ${s.chunk} 個 token 才算一次，位置數比一般的層少 ${Math.round((1 - 1 / s.chunk) * 100)}%。`),
      k("mem", `${s.L} 層裡有 ${lin} 層 Gated DeltaNet，狀態大小固定；只有 ${s.L - lin} 層 MLA 的 KV cache 會隨 context 變長，其中 predictor 的 ${Math.floor(s.pre / 4)} 層只有 1/${s.chunk}。`),
      k("arch", "predictor 先預測接下來一段文字的 concept，decoder 再看著它逐字寫出來。"),
      k("ctx", `最長 ${s.maxPos.toLocaleString()} 個 token；只有 MLA 用 RoPE，θ = ${s.ropeTheta}${s.ropeType ? `，用 ${s.ropeType} 延長` : ""}。`),
      k("use", "Transformers 版每一步都重算整段前文（use_cache = false），實際使用請看官方的 vLLM 或 LMDeploy 做法。"),
    ], train: [
      k("obj", "除了預測下一個 token，還要預測下一個 concept（接下來一組 token 的平均 hidden）。"),
      k("arch", "MUDD 路由：下一層的 Q、K、V 和 residual 各自從前面幾層混合，不是都讀同一條 residual。"),
      k("stable", "attention 和 FFN 的輸出各再做一次 RMSNorm；MLA 的 Q、K 也先做 RMSNorm（QK-Norm）。"),
    ] };
  },
  dims: s => [["hidden", s.H], ["層數", `${s.enc} + ${s.pre} + ${s.dec}`], ["concept", `每 ${s.chunk} 個 token`], ["heads", s.nh], ["FFN", s.I], ["vocab", s.V]],
  sections: s => [
    ["三個 stack", [["Token Encoder", `${s.enc} 層`], ["Concept Predictor", `${s.pre} 層，每 ${s.chunk} 個 token 一個位置`], ["Token Decoder", `${s.dec} 層`], ["codebook", `${s.books} 個 × ${s.codes} 個向量`]]],
    ["Attention", [["每 4 層", "3 層 Gated DeltaNet + 1 層 MLA"], ["MLA", `${s.nh} heads，KV latent ${s.mla.kvRank}`], ["Gated DeltaNet", `${s.gdn.nk} 個 Q、K head / ${s.gdn.nv} 個 V head`]]],
    ["跨層連接", [["self route", `每 ${s.block} 層收一個來源`], ["cross route", `encoder ${s.crossEnc} 個、predictor ${s.crossPre} 個來源`]]],
  ],
};
