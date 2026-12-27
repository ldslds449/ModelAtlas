/*
 * 騰訊 HY4-flash（model_type hy_v4_flash）的語言模型。
 * Transformers 還沒有官方實作，結構依 safetensors 權重名稱、config 和 model card 推斷：
 *   - 4 條 residual stream 的 identity Hyper-Connections（iHC）：每個子層讀取、寫回各 4 個權重，stream 之間不混合
 *   - Gated MLA：sliding window 層（64 heads、θ 1e4）和 sparse 層（32 heads、θ 1e7、壓縮索引選 top-k）交錯
 *   - sandwich norm：attention、FFN 的輸出各再做一次 RMSNorm
 *   - Latent MoE：512 個 expert 在 1536 維的 latent 空間計算，加上一個 shared expert
 *   - 第 2、12、22、32 層有 Engram（n-gram 雜湊查表）
 *   - DFly2 草稿器（model.dfly_layers）：5 層，共用目標模型 sparse 層的 KV cache 和 top-k 索引
 *     Hy4.1 的 DFly2.1 拿掉 Hidden correction，改成在 logit 上修正（logit_correction，低秩投影到詞表），融合多兩組 gate，信心分數也多讀修正用的低秩特徵
 */
import { makeKv } from "../lib/kvcache.js";
import { k } from "../lib/keypointTopics.js";
import { grp, op, par, res, root } from "../lib/graph/ir.js";
import { embedding, gatedMlp, layerStack, lin, lmHead, mlaGrp, normGrp } from "../lib/graph/blocks.js";

function hyperConnection(s, path, body) {
  const { hc, H } = s, x = ["B", "T", H];
  return [
    op("Hyper-Connection 讀取", { kind: "ew", shape: x, sub: `iHC：${hc} 條 stream 加權合併成 1 條`,
      w: [[path + ".hc_pre.hc_fn", [2 * hc, hc * H]], [path + ".hc_pre.hc_base", [2 * hc]], [path + ".hc_pre.hc_scale", [2]]] }),
    body,
    op("Hyper-Connection 寫回", { kind: "ew", shape: ["B", "T", hc, H], sub: `輸出依 ${hc} 個權重加回各條 stream` }),
  ];
}

function compressedIndexer(s, x, path) {
  const { heads, dim, ratio, groupTopk } = s.indexer, [B, T, H] = x;
  const keys = [B, `T/${ratio}`, dim], top = [B, T, `min(T,${groupTopk * ratio})`];
  return grp("Compressed Sparse Indexer", { kind: "attn", shape: top, sub: `IndexPool · 每 ${ratio} 個 token 壓成一個索引 key` }, [
    par([
      { label: "Q", c: [lin("query_projection", path + ".query_projection", s.mla.qRank, heads * dim, [B, T, s.mla.qRank], false)] },
      { label: "K", c: [
        lin("token_key_projection", path + ".token_key_projection", H, dim, x, false),
        normGrp(s, "Token key RMSNorm", path + ".token_key_norm", [B, T, dim]),
        op("每組 token 做 gated pooling", { kind: "mm", shape: keys, sub: `${ratio} 個 token → 1 個 key · 組內位置偏差`,
          w: [[path + ".key_value_projection.weight", [dim, dim]], [path + ".key_gate_projection.weight", [dim, dim]], [path + ".intra_group_ape", [ratio, dim]]] }),
        normGrp(s, "Key RMSNorm", path + ".key_norm", keys),
      ] },
      { label: "權重", c: [lin("head_weight_projection", path + ".head_weight_projection", H, heads, x, false)] },
    ]),
    op("區塊分數：各 head 加權相加", { kind: "mm", shape: [B, T, `T/${ratio}`] }),
    op(`選出 top-${groupTopk} 個區塊`, { kind: "sh", shape: top, sub: `${groupTopk} × ${ratio} = ${groupTopk * ratio} 個 token` }),
  ]);
}

function attention(s, x, path, sparse, draft = false) {
  const nh = sparse ? s.nh : s.swaNh, theta = sparse ? s.thetaSparse : s.thetaSliding;
  return mlaGrp({ ...s, nh, ropeTheta: theta }, x, path, {
    outputGate: true, gateName: "linear_gate", gateLabel: "Gated Attention", gateSub: "× sigmoid(linear_gate(x))，逐元素",
    sink: ".learnable_sink_param",
    keys: sparse ? `min(T,${s.topk})` : `min(T,${s.sliding})`,
    mask: draft ? "讀目標模型的 KV 與 top-k 索引" : sparse ? "縮放 + 只看選出的 token" : `縮放 + sliding window ${s.sliding}`,
    indexer: sparse && !draft ? compressedIndexer(s, x, path + ".compressed_indexer") : null,
  });
}

function latentMoe(s, x, path) {
  const { E, k: topk, I, sharedI, scale } = s.moe, [B, T, H] = x, z = s.latent, Z = [B, T, z];
  return grp("MoE", { kind: "mlp", shape: x, sub: `${E} experts · top-${topk} · latent ${z}` }, [
    lin("router", path + ".gate", H, E, x, false),
    op("sigmoid → top-k", { kind: "sm", shape: [B, T, topk], sub: `偏差只用於選 expert；權重正規化後 × ${scale}`,
      w: [[path + ".gate.e_score_correction_bias", [E]]] }),
    par([
      { label: "ROUTED", c: [
        lin("routed_expert_down_proj", path + ".routed_expert_down_proj", H, z, x, false),
        op("gate_up_proj", { kind: "mm", shape: [B, T, topk, 2 * I], w: [[path + ".experts.gate_up_proj", [E, 2 * I, z]]] }),
        op("SwiGLU", { kind: "ew", shape: [B, T, topk, I], sub: `clamp ±${s.swigluLimit}` }),
        op("down_proj", { kind: "mm", shape: [B, T, topk, z], w: [[path + ".experts.down_proj", [E, z, I]]] }),
        op("加權相加", { kind: "ew", shape: Z, sub: `top-${topk} 輸出 × router 權重` }),
        lin("routed_expert_up_proj", path + ".routed_expert_up_proj", z, H, Z, false),
      ] },
      { label: "SHARED", c: [gatedMlp(s, x, path + ".shared_experts", sharedI, null, "Shared Expert")] },
    ]),
    op("相加", { kind: "ew", shape: x }),
  ]);
}

function engram(s, layer, rows) {
  const { hc, H } = s, e = s.engram, width = e.heads * e.dim, look = ["B", "T", width], x = ["B", "T", H];
  const path = `model.layers.${layer}.engram_layer`;
  return grp(`第 ${layer + 1} 層`, { kind: "emb", shape: ["B", "T", hc, H], sub: `${rows.toLocaleString()} 列`, to: [`第 ${layer + 1} 層的 residual stream`] }, [
    op("Token n-gram → 雜湊查表", { kind: "emb", shape: look, sub: `${e.ngrams.join("、")}-gram · ${e.heads} 個 head × ${e.dim}`,
      w: [[path + ".multi_head_embedding.embedding.weight", [rows, e.dim]]] }),
    grp("每個 head 的 RMSNorm", { kind: "norm", shape: look, repeat: e.heads, rvar: "k" }, [
      op("× weight", { kind: "ew", shape: ["B", "T", e.dim], w: [[path + ".lookup_per_head_norms.{k}.weight", [e.dim]]] })]),
    lin("value_proj", path + ".value_proj", width, H, look, true),
    grp("每條 stream 的閘門", { kind: "ew", shape: x, repeat: hc, rvar: "j" }, [
      lin("key_projs", path + ".key_projs.{j}", width, H, look, true),
      op("RMSNorm(key) · RMSNorm(stream) → sigmoid", { kind: "ew", shape: ["B", "T", 1],
        w: [[path + ".norm_key.{j}.weight", [H]], [path + ".norm_query.{j}.weight", [H]]] }),
      op("閘門 × value × scale", { kind: "ew", shape: x, w: [[path + ".unified_per_hc_scales.{j}", [H]]] }),
    ]),
    op("加回各條 residual stream", { kind: "ew", shape: ["B", "T", hc, H], w: [[path + ".unified_pre_gamma", [H]]] }),
  ]);
}

function dfly(s) {
  const d = s.dflash, { H } = s, n = d.block, x = ["B", n, H], P = "model.dfly_layers", L = P + ".{d}";
  const two = ["B", n, 2 * H], target = d.layers.map(i => i + 1).join("、");
  const lc = d.logit;
  return grp(lc ? "DFly2.1 Draft" : "DFly2 Draft", { kind: "layer", shape: ["B", n, s.V], sub: `speculative decoding 草稿器 · 一次草擬 ${n} 個 token · ${d.L} 層` }, [
    op("草稿區塊", { kind: "io", shape: ["B", n], sub: "已知 token + mask token" }),
    op("Token Embedding（共用）", { kind: "emb", shape: x }),
    grp("MTP fusion", { kind: "mm", shape: x, sub: "embedding 和目標模型的 hidden 合併" }, [
      par([{ label: "EMB", c: [normGrp(s, "RMSNorm", P + ".mtp_fusion.enorm", x)] },
        { label: "HIDDEN", c: [normGrp(s, "RMSNorm", P + ".mtp_fusion.hnorm", x)] }]),
      op("concat", { kind: "sh", shape: two }),
      lin("eh_proj", P + ".mtp_fusion.eh_proj", 2 * H, H, two, false),
      op("× gate", { kind: "ew", shape: x, sub: d.gates.length > 1 ? `${d.gates.length} 組逐維的 gate` : undefined, w: d.gates.map(g => [P + ".mtp_fusion." + g, [H]]) }),
    ]),
    !lc && grp("Hidden correction", { kind: "mlp", shape: x }, [
      par([{ label: "EMB", c: [normGrp(s, "RMSNorm", P + ".hidden_correction.embed_norm", x)] },
        { label: "HIDDEN", c: [normGrp(s, "RMSNorm", P + ".hidden_correction.hidden_norm", x)] }]),
      op("concat", { kind: "sh", shape: two }),
      par([{ label: "GATE", c: [lin("gate_proj", P + ".hidden_correction.gate_proj", 2 * H, H, two, false), op("SiLU", { kind: "ew", shape: x })] },
        { label: "UP", c: [lin("up_proj", P + ".hidden_correction.up_proj", 2 * H, H, two, false)] }]),
      op("gate ⊙ up", { kind: "ew", shape: x }),
      lin("down_proj", P + ".hidden_correction.down_proj", H, H, x, false),
    ]),
    grp("Draft Layer", { kind: "layer", shape: x, repeat: d.L, rvar: "d", sub: `共用目標模型第 ${target} 層（sparse 層）的 KV cache 和 top-k 索引` }, [
      res(normGrp(s, "RMSNorm", L + ".input_layernorm", x), attention(s, x, L + ".self_attn", true, true),
        normGrp(s, "Post-attention RMSNorm", L + ".self_attn.post_proj_norm", x)),
      res(normGrp(s, "RMSNorm", L + ".post_attention_layernorm", x), gatedMlp(s, x, L + ".mlp", d.I)),
    ]),
    normGrp(s, "Final RMSNorm", P + ".final_norm", x),
    lc && grp("Logit correction（低秩特徵）", { kind: "mlp", shape: ["B", n, lc.rank], sub: `${2 * H} → ${lc.I} → ${lc.rank}` }, [
      par([{ label: "EMB", c: [normGrp(s, "RMSNorm", P + ".logit_correction.embed_norm", x)] },
        { label: "HIDDEN", c: [normGrp(s, "RMSNorm", P + ".logit_correction.hidden_norm", x)] }]),
      op("concat", { kind: "sh", shape: two }),
      par([{ label: "GATE", c: [lin("gate_proj", P + ".logit_correction.gate_proj", 2 * H, lc.I, two, false), op("SiLU", { kind: "ew", shape: ["B", n, lc.I] })] },
        { label: "UP", c: [lin("up_proj", P + ".logit_correction.up_proj", 2 * H, lc.I, two, false)] }]),
      op("gate ⊙ up", { kind: "ew", shape: ["B", n, lc.I] }),
      lin("down_proj", P + ".logit_correction.down_proj", lc.I, lc.rank, ["B", n, lc.I], false),
    ]),
    par([{ label: "TOKEN", c: [op("LM Head（共用）", { kind: "emb", shape: ["B", n, s.V] }),
        lc && op("+ logit 修正", { kind: "mm", shape: ["B", n, s.V], sub: `低秩特徵 ${lc.rank} → ${s.V}，每個位置有自己的倍率（${lc.slots} 個）`,
          w: [[P + ".logit_correction.out_proj.weight", [s.V, lc.rank]], [P + ".logit_correction.slot_scale", [lc.slots]]] })] },
      { label: "信心", c: [lin("confidence_head", P + ".confidence_head.proj", H + (d.confidenceLc ? lc.rank : 0), 1, d.confidenceLc ? ["B", n, H + lc.rank] : x, true)] }]),
  ]);
}

export default {
  id: "hyv4",
  name: "HY4",
  modelTypes: ["hy_v4_flash"],
  spec(c, cfg, { warnings }) {
    const L = c.num_hidden_layers, H = c.hidden_size;
    const sliding = (c.swa_pattern || c.layer_types.map(t => t === "sliding_attention" ? 1 : 0)).slice(0, L);
    const rp = c.rope_parameters || {}, rope = rp.deepseek_sparse_attention || rp;
    // engram_layer_ids 是從 1 開始的層號（權重在 model.layers.{id − 1}）
    const engramIds = (c.engram_layer_ids || []).map(i => i - 1);
    const engramRows = Object.fromEntries(engramIds.map(i => [i, (c.engram_layer_head_vocab_sizes?.[i + 1] || []).flat().reduce((a, b) => a + b, 0)]));
    const ngrams = Array.from({ length: (c.engram_max_ngram_size ?? 3) - 1 }, (_, i) => i + 2);
    const dims = c.engram_n_embed_per_ngram / c.engram_n_head_per_ngram;
    const dfL = cfg.dfly_num_hidden_layers ?? 0;
    if (dfL && cfg.dfly_intermediate_size == null) warnings.push(`config 沒有 DFly2 草稿層的 FFN 大小，依權重用 3 × hidden = ${3 * H}。`);
    warnings.push("Transformers 還沒有 hy_v4_flash 的實作，Hyper-Connection、Engram、壓縮索引的計算細節依權重名稱和 model card 推斷。");
    return {
      H, L, V: c.vocab_size, maxPos: c.max_position_embeddings, tie: c.tie_word_embeddings ?? false, norm: "rms", eps: c.rms_norm_eps,
      act: c.hidden_act, I: c.intermediate_size, nh: c.num_attention_heads, nkv: c.num_attention_heads, swaNh: c.swa_num_attention_heads ?? c.num_attention_heads,
      hd: c.qk_head_dim, sliding: c.sliding_window, topk: c.index_topk, swigluLimit: c.swiglu_limit,
      thetaSliding: rp.sliding_attention?.rope_theta ?? rope.rope_theta, thetaSparse: rope.rope_theta,
      mrope: rope.mrope_section ? { section: rope.mrope_section, interleaved: !!rope.mrope_interleaved } : null,
      mla: { qRank: c.q_lora_rank, kvRank: c.kv_lora_rank, nope: c.qk_nope_head_dim, rotary: c.qk_rope_head_dim, value: c.v_head_dim },
      dsa: { topk: c.index_topk },
      indexer: { heads: c.compressed_indexer_num_attention_heads ?? c.index_n_heads, dim: c.compressed_indexer_head_dim ?? c.index_head_dim,
        ratio: c.compressed_indexer_compress_ratio ?? 4, groupTopk: c.compressed_indexer_group_topk ?? c.index_topk / 4 },
      hc: c.hc_mult, sandwich: !!c.sandwich_norm, sinks: !!c.learnable_sink,
      latent: c.routed_expert_hidden_size,
      moe: { E: c.n_routed_experts, k: c.num_experts_per_tok, I: c.moe_intermediate_size, sharedI: c.moe_intermediate_size * (c.n_shared_experts ?? 1),
        sharedN: c.n_shared_experts, sharedGate: false, router: "sigmoid", normTopk: !!c.norm_topk_prob, nGroup: null, topkGroup: null,
        scale: c.routed_scaling_factor, auxCoef: c.moe_aux_loss_coeff ?? null, correctionBias: true },
      engramLayers: engramIds, engramRows, engram: { ngrams, heads: ngrams.length * c.engram_n_head_per_ngram, dim: dims },
      layerTypes: sliding.map(w => w ? "sliding_attention" : "deepseek_sparse_attention"),
      ffnTypes: (c.mlp_layer_types || []).slice(0, L).map(t => t === "dense" ? "dense" : "moe"),
      dflash: dfL ? { L: dfL, block: cfg.dfly_block_size, I: cfg.dfly_intermediate_size ?? 3 * H, layers: cfg.dfly_target_kv_layers || [],
        gates: cfg.dfly_use_mtp_fuse012 ? ["gate", "gate1", "gate2"] : ["gate"],
        logit: cfg.dfly_enable_logit_correction ? { rank: cfg.dfly_logit_correction_rank, I: cfg.dfly_logit_correction_intermediate_size, slots: cfg.dfly_logit_correction_num_slots } : null,
        confidenceLc: !!(cfg.dfly_enable_logit_correction && cfg.dfly_confidence_head_with_lc) } : null,
    };
  },
  build(s) {
    const x = ["B", "T", s.H], streams = ["B", "T", s.hc, s.H];
    const keys = s.layerTypes.map((t, i) => `${t}|${s.ffnTypes[i]}`);
    const layer = (key, start, count, idx) => {
      const [type, ffn] = key.split("|"), sparse = type === "deepseek_sparse_attention", P = `model.layers.${idx}`;
      return grp(sparse ? "Sparse MLA Decoder Layer" : "Decoder Layer（local）", { kind: "layer", shape: streams, repeat: count, rvar: "i",
        sub: sparse ? `${s.nh} heads · top-${s.topk} token` : `${s.swaNh} heads · window ${s.sliding}` }, [
        hyperConnection(s, P + ".hc_attn_layer", [
          normGrp(s, "RMSNorm", P + ".input_layernorm", x),
          attention(s, x, P + ".self_attn", sparse),
          normGrp(s, "Post-attention RMSNorm", P + ".self_attn.post_proj_norm", x),
        ]),
        hyperConnection(s, P + ".hc_mlp_layer", [
          normGrp(s, "RMSNorm", P + ".post_attention_layernorm", x),
          ffn === "dense" ? gatedMlp(s, x, P + ".mlp", s.I) : latentMoe(s, x, P + ".mlp"),
          normGrp(s, "Post-FFN RMSNorm", P + (ffn === "dense" ? ".mlp.post_fc2_norm" : ".mlp.combine_output_norm"), x),
        ]),
      ]);
    };
    return root(
      op("input_ids", { kind: "io", shape: ["B", "T"] }),
      embedding(s, x, "model.embed_tokens.weight"),
      op("複製成多條 residual stream", { kind: "sh", shape: streams, sub: `${s.hc} 條` }),
      // Engram 只在少數幾層，畫成層堆疊前的一組（各自標出加到哪一層），其餘的層才能合併成 Layer Block
      s.engramLayers.length && grp("Engram", { kind: "emb", shape: streams,
        sub: `n-gram 查表 · 加在第 ${s.engramLayers.map(i => i + 1).join("、")} 層的 attention 之前` },
        s.engramLayers.map(i => engram(s, i, s.engramRows[i]))),
      layerStack(keys, layer, { prefix: "model.layers", x: streams }),
      op("Hyper-Connection 合併", { kind: "ew", shape: x, sub: `${s.hc} 條 stream → 1 條`,
        w: [["model.hc_head.hc_head_fn", [s.hc, s.hc * s.H]], ["model.hc_head.hc_head_base", [s.hc]], ["model.hc_head.hc_head_scale", [1]]] }),
      normGrp(s, "Final RMSNorm", "model.norm", x),
      lmHead(s, x, { note: " · FP32" }),
      op("logits", { kind: "io", shape: ["B", "T", s.V] }),
      s.dflash && dfly(s),
    );
  },
  kv(s) {
    const latent = s.mla.kvRank + s.mla.rotary, sparse = s.layerTypes.filter(t => t !== "sliding_attention").length;
    return makeKv([
      { name: "MLA latent（sparse 層）", layers: sparse, elems: latent, what: `KV latent ${s.mla.kvRank} + RoPE key ${s.mla.rotary}` },
      { name: "MLA latent（sliding 層）", layers: s.L - sparse, elems: latent, what: `同上，只留最近 ${s.sliding} 個 token`, window: s.sliding },
      { name: "壓縮索引 key", layers: sparse, elems: s.indexer.dim / s.indexer.ratio, what: `每 ${s.indexer.ratio} 個 token 一個 ${s.indexer.dim} 維 key` },
    ], [], { full: s.layerTypes.reduce((a, t) => a + (t === "sliding_attention" ? s.swaNh : s.nh) * (s.hd + s.mla.value), 0) * 2 });
  },
  keyPoints: (s) => ({
    infer: [
      k("mem", `MLA 每層每個 token 只存 ${s.mla.kvRank + s.mla.rotary} 個數；${s.L - s.layerTypes.filter(t => t !== "sliding_attention").length} 層是 sliding window ${s.sliding}，只留最近的 token。`),
      k("cost", `sparse 層用壓縮索引（每 ${s.indexer.ratio} 個 token 一個 key）選出 ${s.topk} 個 token，長文的 attention 計算量不隨長度增加。`),
      k("arch", `Latent MoE：${s.moe.E} 個 expert 選 ${s.moe.k} 個，在 ${s.latent} 維的 latent 空間計算，再投影回 ${s.H} 維。`),
      k("arch", `${s.hc} 條 residual stream 的 identity Hyper-Connections（iHC）；第 ${s.engramLayers.map(i => i + 1).join("、")} 層加上 Engram（2-gram、3-gram 雜湊查表，${(Object.values(s.engramRows).reduce((a, b) => a + b, 0) * s.engram.dim / 1e9).toFixed(1)}B 參數，每個 token 只讀幾列）。`),
      s.dflash && k("cost", `內建 ${s.dflash.logit ? "DFly2.1" : "DFly2"} 草稿器（${s.dflash.L} 層），共用主模型 sparse 層的 KV cache 和 top-k 索引，不另外占 KV 記憶體；一次草擬 ${s.dflash.block} 個 token 再由主模型驗證。`),
    ].filter(Boolean),
    train: [
      k("stable", "Sandwich norm：attention 和 FFN 的輸出各再做一次 RMSNorm，加上可學習的 attention sink 與輸出 gate。"),
      k("obj", `router 用 sigmoid 加 bias 調整負載，aux loss 係數 ${s.moe.auxCoef}。`),
    ],
  }),
};
