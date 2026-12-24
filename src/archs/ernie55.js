/*
 * ERNIE 5.5 Flash（ernie5_5_moe）。Hub 上沒有 modeling 程式，結構依 model card 的架構圖、官方部落格和 safetensors header：
 *   - compress_ratios：128 = HCA（每 128 個 token 壓成 1 個 KV，另外看最近 sliding_window 個 token），-2 = MLA + DSA（看整段 context，但只選 top-k 個 token）
 *   - 兩種 attention 都有：從 Q latent 算的輸出 gate（Low-Rank Gated Attention）、VHA postmix（head 之間的低秩混合 I + UVᵀ）
 *   - MoE：兩個 router 一起打分數（Multi-Router），expert 在 latent 維度裡計算，每個 expert 另有一個學得的倍率
 *   - residual 是 mHC（hc_mult 條 stream）；LM head 後面有 MultiMax（分段的 temperature）
 */
import { grp, op, par, root } from "../lib/graph/ir.js";
import { embedding, gatedMlp, layerStack, lin, lmHead, mlaGrp, normGrp, ropeGrp, sparseIndexer } from "../lib/graph/blocks.js";
import { makeKv } from "../lib/kvcache.js";
import { k } from "../lib/keypointTopics.js";

const postmix = (s, p, shape) => op("VHA postmix", { kind: "mm", shape, sub: `head 之間的低秩混合：I + UVᵀ（rank ${s.vhaRank}）`,
  w: [[p + ".vha_postmix_U", [s.nh, s.vhaRank]], [p + ".vha_postmix_V", [s.nh, s.vhaRank]]] });

function hca(s, x, p, ratio) {
  const [B, T, H] = x, { nh, hd, qRank, rotary, outGroups, outRank } = s, core = p + ".core_attention", c = core + ".compressor";
  const latent = [B, T, qRank], q = [B, nh, T, hd], packed = [B, `T/${ratio}`, hd], grouped = [B, T, outGroups * outRank];
  const long = { ...s, ropeTheta: s.compressTheta, ropeType: null };
  return grp("Heavily Compressed Attention", { kind: "attn", shape: x, sub: `${nh} Q heads · 共用 1 組 KV · head_dim ${hd} · 最近 ${s.sliding} 個 token + 每 ${ratio} 個 token 壓成 1 個` }, [
    par([
      { label: "Q", c: [
        lin("linear_q_down_proj", p + ".linear_q_down_proj", H, qRank, x, false), normGrp(s, "Q latent RMSNorm", p + ".q_layernorm", latent),
        lin("linear_q_up_proj", p + ".linear_q_up_proj", qRank, nh * hd, latent, false),
        op("RMSNorm（無權重）", { kind: "norm", shape: q, sub: "QK-Norm" }), ropeGrp(s, [B, nh, T, rotary])] },
      { label: "最近的 KV", c: [
        lin("linear_kv_proj", p + ".linear_kv_proj", H, hd, x, false), normGrp(s, "KV RMSNorm", p + ".kv_layernorm", [B, T, hd]), ropeGrp(s, [B, T, rotary]),
        op("Sliding KV cache", { kind: "sh", shape: [B, s.sliding, hd], sub: `K 和 V 是同一個向量，只留最近 ${s.sliding} 個` })] },
      { label: "壓縮 KV", c: [grp("KV Compressor", { kind: "attn", shape: packed, sub: `每 ${ratio} 個 token → 1 個` }, [
        lin("linear_wkv", c + ".linear_wkv", H, hd, x, false), lin("linear_wgate", c + ".linear_wgate", H, hd, x, false),
        op("位置偏差 + softmax gate", { kind: "sm", shape: [B, T, hd], sub: "區塊內逐維算權重", w: [[c + ".ape", [ratio, hd]]] }),
        op("加權壓縮", { kind: "ew", shape: packed }), normGrp(s, "RMSNorm", c + ".norm", packed), ropeGrp(long, [B, `T/${ratio}`, rotary])])] },
    ]),
    op("Attention + sink", { kind: "mm", shape: q, sub: "query 同時看兩種 KV", w: [[core + ".attn_sink", [nh]]] }),
    postmix(s, p, q),
    op("Grouped output projection", { kind: "mm", shape: grouped, sub: `${outGroups} 組，各自 ${nh * hd / outGroups} → ${outRank}`, w: [[p + ".linear_o_group_proj", [outGroups * outRank, nh * hd / outGroups]]] }),
    op("× sigmoid(gate_proj(Q latent))", { kind: "ew", shape: grouped, sub: "gate 從 Q latent 算，不是從 hidden state", w: [[p + ".gate_proj.weight", [outGroups * outRank, qRank]]] }),
    lin("o_proj", p + ".o_proj", outGroups * outRank, H, grouped, false),
  ]);
}

function sparseMla(s, x, p) {
  const { heads: nh, mla } = s.full, a = { ...s, nh, mla };
  return mlaGrp(a, x, p, {
    dsa: s.dsa, indexer: sparseIndexer(a, x, p + ".core_attention.indexer", s.dsa), sink: ".core_attention.softmax_offset",
    postmix: postmix({ ...s, nh }, p, ["B", nh, "T", mla.value]),
    outputGate: true, gateName: "gate_proj", gateIn: mla.qRank, gateLabel: "× sigmoid(gate_proj(Q latent))", gateSub: "gate 從 Q latent 算，不是從 hidden state",
  });
}

function multiRouterMoe(s, x, p) {
  const { E, k: top, I, sharedI } = s.moe, D = s.latent, z = ["B", "T", D], names = { gate: "w1", up: "w3", down: "w2" };
  return grp("Latent MoE", { kind: "mlp", shape: x, sub: `${E} experts · 每個 token 用 top-${top} · ${s.routers} 個 router · expert 在 ${D} 維裡計算` }, [
    par(Array.from({ length: s.routers }, (_, i) => ({ label: `ROUTER ${i + 1}`, c: [
      op("router", { kind: "mm", shape: ["B", "T", E], sub: `Linear ${s.H} → ${E}`, w: [[`${p}.gate.weight${i ? "_" + i : ""}`, [E, s.H]]] }),
      op("sigmoid", { kind: "ew", shape: ["B", "T", E] })] }))),
    op("合併分數 → top-k", { kind: "sm", shape: ["B", "T", top], sub: "偏差只用於選擇 expert；選中的權重正規化，再乘每個 expert 學得的倍率",
      w: [[p + ".e_score_correction_bias", [E]], [p + ".gate.routed_scaling_factor_param", [E]]] }),
    par([
      { label: "ROUTED", c: [
        lin("fc1_latent_proj", p + ".fc1_latent_proj", s.H, D, x, false),
        gatedMlp(s, z, p + ".experts.{e}", I, names, "Expert", { repeat: E, rvar: "e" }),
        op("加權相加", { kind: "ew", shape: z }), normGrp(s, "RMSNorm", p + ".latent_norm", z),
        lin("fc2_latent_proj", p + ".fc2_latent_proj", D, s.H, z, false)] },
      { label: "SHARED", c: [gatedMlp(s, x, p + ".shared_experts", sharedI, names, "Shared Expert")] },
    ]),
    op("相加", { kind: "ew", shape: x, sub: "routed + shared" }),
  ]);
}

export default {
  id: "ernie55",
  name: "ERNIE 5.5（HCA + 稀疏 MLA）",
  modelTypes: ["ernie5_5_moe"],
  spec(c, cfg, { warnings }) {
    const L = c.num_hidden_layers, ratios = c.compress_ratios.slice(0, L), I = c.moe_intermediate_size, rs = c.rope_scaling;
    warnings.push("Hub 上沒有這個模型的 modeling 程式：結構依官方架構圖和 safetensors header，VHA postmix 的 rank（16）、router 的數量（2）和兩個 router 的分數怎麼合併，config 都沒有寫。");
    return { H: c.hidden_size, L, I: c.intermediate_size, V: c.vocab_size, nh: c.num_attention_heads, nkv: 1, hd: c.head_dim, maxPos: c.max_position_embeddings,
      norm: "rms", eps: c.rms_norm_eps, tie: c.tie_word_embeddings ?? false, act: c.hidden_act,
      situ: c.hidden_act === "situ" ? { beta: c.activation_situ_beta, linear: c.activation_situ_linear_beta } : null,
      ropeTheta: c.rope_theta, ropeType: rs?.type ?? rs?.rope_type ?? null, compressTheta: c.compress_rope_theta, rotary: c.qk_rope_head_dim, qRank: c.q_lora_rank, sliding: c.sliding_window,
      outGroups: c.o_groups, outRank: c.o_lora_rank, vhaRank: c.vha_rank ?? 16, ratios,
      layerTypes: ratios.map(r => r > 0 ? `compressed_${r}` : "deepseek_sparse_attention"),
      ffnTypes: ratios.map((_, i) => i < c.first_k_dense_replace ? "dense" : "moe"),
      full: { heads: c.hybrid_mla_num_attention_heads, mla: { qRank: c.hybrid_mla_q_lora_rank, kvRank: c.hybrid_mla_kv_lora_rank, nope: c.hybrid_mla_qk_nope_head_dim, rotary: c.hybrid_mla_qk_rope_head_dim, value: c.hybrid_mla_v_head_dim } },
      dsa: { heads: c.index_n_heads, width: c.index_head_dim, topk: c.index_topk },
      hc: c.hc_mult, sinkhorn: c.hc_sinkhorn_iters, latent: c.moe_latent_size, routers: c.num_routers ?? 2, multimax: c.multimax === "lm_head" ? 4 : 0,
      moe: { E: c.n_routed_experts, k: c.num_experts_per_tok, I, sharedI: c.n_shared_experts * I, sharedN: c.n_shared_experts, sharedGate: false, router: c.scoring_func, normTopk: c.norm_topk_prob,
        nGroup: null, topkGroup: null, scale: c.routed_scaling_factor, auxCoef: null, correctionBias: true },
      mtp: c.num_nextn_predict_layers ?? 0, dspark: c.dspark_block_size ?? 0 };
  },
  build(s) {
    const x = ["B", "T", s.H], streams = ["B", "T", s.hc, s.H], mixed = (2 + s.hc) * s.hc;
    const layer = (key, start, count, index) => {
      const [ratio, ffn] = key.split("|"), P = `model.layers.${index}`;
      const hc = (name, norm, block) => { const h = `${P}.${name}_hyper_connection`; return [
        op("mHC 讀取與混合", { kind: "ew", shape: x, sub: `Sinkhorn × ${s.sinkhorn}`, w: [[h + ".mapping_proj.weight", [s.hc * s.H, mixed]], [h + ".bias", [mixed]],
          ...["pre", "post", "res"].map(n => [`${h}.alpha_${n}`, [1]])] }),
        normGrp(s, "RMSNorm", `${P}.${norm}`, x), block, op("mHC 寫回 residual streams", { kind: "ew", shape: streams })]; };
      return grp(+ratio > 0 ? "HCA Decoder Layer" : "Sparse MLA Decoder Layer", { kind: "layer", shape: streams, repeat: count, rvar: "i", sub: count === 1 ? `第 ${start + 1} 層` : undefined }, [
        hc("self_attention", "input_layernorm", +ratio > 0 ? hca(s, x, P + ".self_attn", +ratio) : sparseMla(s, x, P + ".self_attn")),
        hc("mlp", "post_attention_layernorm", ffn === "dense" ? gatedMlp(s, x, P + ".mlp", s.I) : multiRouterMoe(s, x, P + ".block_sparse_moe")),
      ]);
    };
    const head = "model.mhc_contract.hc_head_", logits = ["B", "T", s.V];
    return root(op("input_ids", { kind: "io", shape: ["B", "T"] }), embedding(s, x, "model.embed_tokens.weight"),
      op("展開 residual streams", { kind: "sh", shape: streams }),
      layerStack(s.ratios.map((r, i) => `${r}|${s.ffnTypes[i]}`), layer, { x: streams }),
      op("mHC 合併 residual streams", { kind: "ew", shape: x, w: [[head + "fn", [s.hc * s.H, s.hc]], [head + "base", [s.hc]], [head + "scale", [1]]] }),
      normGrp(s, "Final RMSNorm", "model.norm", x), lmHead(s, x),
      s.multimax && op("MultiMax", { kind: "ew", shape: logits, sub: "依 logit 的大小分段，每段乘自己的 temperature：壓低不可能的 token，保留幾個合理的候選",
        w: [["model.lm_head.multimax_ranges", [s.multimax]], ["model.lm_head.multimax_ts", [s.multimax]]] }),
      op("logits", { kind: "io", shape: logits }),
      s.mtp && op("ECHO（MTP）", { kind: "io", sub: "把主模型的最後一層再跑一次，預測更後面的 token；額外的投影權重未畫出" }),
      s.dspark && op("DSpark 草稿頭", { kind: "io", sub: `speculative decoding 用，一次提出 ${s.dspark} 個 token；權重在 model.mtp.*，未畫出` }));
  },
  kv(s) {
    const packed = s.ratios.filter(r => r > 0), full = s.L - packed.length, ratio = packed[0];
    return makeKv([
      { name: "MLA", layers: full, elems: s.full.mla.kvRank + s.full.mla.rotary, what: `壓縮 KV ${s.full.mla.kvRank} + 位置 key ${s.full.mla.rotary}` },
      { name: "DSA indexer", layers: full, elems: s.dsa.width, what: "每個 token 的索引 key" },
      { name: `HCA 壓縮 KV ${ratio}:1`, layers: packed.length, elems: s.hd / ratio, what: `${s.hd} 維 ÷ ${ratio}` },
      { name: "HCA sliding KV", layers: packed.length, elems: s.hd, what: "K、V 共用一個向量", window: s.sliding },
    ]);
  },
  keyPoints(s) {
    const n = s.ratios.filter(r => r > 0).length, ratio = s.ratios.find(r => r > 0);
    return { infer: [
      k("mem", `${s.L} 層裡有 ${n} 層 HCA，每 ${ratio} 個 token 只存 1 個 KV；只有 ${s.L - n} 層 MLA 每個 token 都存。`),
      k("ctx", `MLA 層用索引器選 token，每個 query 最多看 ${s.dsa.topk} 個；HCA 層看全部壓縮後的 KV，加上最近 ${s.sliding} 個 token。`),
      k("arch", `HCA 的序列短、計算便宜，head_dim 用 ${s.hd}；MLA 逐 token 計算比較貴，head_dim 只有 ${s.full.mla.value}。`),
      k("cost", `MoE：${s.moe.E} 選 ${s.moe.k}，expert 在 ${s.latent} 維（hidden 的一半）裡計算。`),
    ], train: [
      k("obj", `${s.routers} 個獨立初始化的 router 一起選 expert：只靠一個 router 選錯時，另一個可以補救；啟用的 expert 數不變。`),
      k("stable", "輸出 gate 從 Q latent 算，不是從 hidden state 算，gate 的權重少 75%。"),
      k("stable", `Residual 是 ${s.hc} 條 stream 的 mHC；expert 用 SiTU-GLU，加總後先做 RMSNorm 再投影回 hidden。`),
      s.mtp && k("obj", "ECHO 用主模型自己的最後一層預測更後面的 token，不另外加 MTP 層。"),
    ].filter(Boolean) };
  },
};
