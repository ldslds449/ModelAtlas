import { makeKv } from "../lib/kvcache.js";
import { grp, op, par, root } from "../lib/graph/ir.js";
import { embedding, gatedMlp, layerStack, lin, lmHead, normGrp, ropeGrp } from "../lib/graph/blocks.js";

function compressor(s, x, path, ratio, width) {
  const channels = ratio === 4 ? 2 * width : width;
  const compressed = ["B", `T/${ratio}`, width];
  return grp("KV Compressor", { kind: "attn", shape: compressed }, [
    lin("wkv", path + ".wkv", s.H, channels, x, false),
    lin("wgate", path + ".wgate", s.H, channels, x, false),
    op("位置偏差 + softmax gate", { kind: "sm", shape: ["B", "T", channels], w: [[path + ".ape", [ratio, channels]]] }),
    op("加權壓縮", { kind: "ew", shape: compressed, sub: ratio === 4 ? "重疊區塊" : "非重疊區塊" }),
    normGrp(s, "RMSNorm", path + ".norm", compressed),
    ropeGrp({ ...s, ropeTheta: s.compressTheta }, ["B", `T/${ratio}`, s.rotary]),
  ]);
}

function attention(s, x, path, ratio, ownsKv, ownsIndex, candidateMode) {
  const { H, nh, hd, qRank, rotary, outGroups, outRank, indexHeads, indexDim, indexTopk } = s;
  const latent = ["B", "T", qRank], q = ["B", "T", nh, hd], kv = ["B", "T", hd];
  const grouped = ["B", "T", outGroups * outRank];
  const compressed = ["B", `T/${ratio}`, hd], index = path + ".indexer", comp = path + ".compressor";
  const v41 = s.v41;
  return grp("Hybrid Sparse Attention", { kind: "attn", shape: x, sub: `視窗 ${s.sliding}${ratio ? ` · 壓縮 ${ratio}:1` : ""}` }, [
    par([
      { label: "Q", c: [
        lin("wq_a", path + ".wq_a", H, qRank, x, false),
        normGrp(s, "Q latent RMSNorm", path + ".q_norm", latent),
        lin("wq_b", path + ".wq_b", qRank, nh * hd, latent, false),
        op("RMSNorm（無權重）", { kind: "norm", shape: q }),
        ropeGrp(s, ["B", "T", nh, rotary]),
      ] },
      { label: "共享 KV", c: [
        lin("wkv", path + ".wkv", H, hd, x, false),
        normGrp(s, "KV RMSNorm", path + ".kv_norm", kv),
        ropeGrp(s, ["B", "T", rotary]),
        op("Sliding KV cache", { kind: "sh", shape: ["B", s.sliding, hd] }),
      ] },
      ...(ratio ? [{ label: "壓縮 KV", c: v41 ? ownsKv ? [
        lin("wkv", comp + ".wkv", H, hd, x, false),
        ratio > 1 && lin("wgate", comp + ".wgate", H, hd, x, false),
        ratio > 1 && op("softmax 加權池化", { kind: "sm", shape: compressed }),
        normGrp(s, "RMSNorm", comp + ".norm", compressed),
        ropeGrp({ ...s, ropeTheta: s.compressTheta }, ["B", `T/${ratio}`, rotary]),
      ] : [op("沿用較早層的壓縮 KV", { kind: "sh", shape: compressed })]
        : [compressor(s, x, comp, ratio, hd)] }] : []),
      ...(v41 && ratio ? [{ label: "Indexer", c: ownsIndex ? [
        lin("wq_b", index + ".wq_b", qRank, indexHeads * indexDim, latent, false),
        lin("weights_proj", index + ".weights_proj", H, indexHeads, x, false),
        ownsKv ? [lin("wk", index + ".wk", hd, indexDim, compressed, false),
          normGrp(s, "Indexer RMSNorm", index + ".k_norm", ["B", `T/${ratio}`, indexDim])]
          : op("沿用較早層的索引 key", { kind: "sh", shape: ["B", `T/${ratio}`, indexDim] }),
        candidateMode === "read" && op("用前層的候選區塊縮小搜尋範圍", { kind: "sh", shape: ["B", "T", s.candidateBlocks] }),
        op("ReLU scores · 加權合併 → top-k", { kind: "sm", shape: ["B", "T", indexTopk] }),
        candidateMode === "write" && op("保留候選區塊供後續層重排", { kind: "sh", shape: ["B", "T", s.candidateBlocks] }),
      ] : [op("沿用較早層的 top-k 索引", { kind: "sh", shape: ["B", "T", indexTopk] })] }]
        : ratio === 4 ? [{ label: "Indexer", c: [
        lin("wq_b", path + ".indexer.wq_b", qRank, indexHeads * indexDim, latent, false),
        lin("weights_proj", path + ".indexer.weights_proj", H, indexHeads, x, false),
        compressor(s, x, path + ".indexer.compressor", ratio, indexDim),
        op("ReLU scores · 加權合併 → top-k", { kind: "sm", shape: ["B", "T", indexTopk] }),
      ] }] : []),
    ]),
    op("Sparse attention + sink", { kind: "mm", shape: q, w: [[path + ".attn_sink", [nh]]] }),
    op("Inverse RoPE", { kind: "rope", shape: q }),
    op("Grouped output projection", { kind: "mm", shape: grouped,
      w: [[path + ".wo_a.weight", [outGroups * outRank, nh * hd / outGroups]]] }),
    lin("wo_b", path + ".wo_b", outGroups * outRank, H, grouped, false),
  ]);
}

function feedForward(s, x, path, hash) {
  const { E, k, I } = s.moe, names = { gate: "w1", up: "w3", down: "w2" };
  return grp("MoE", { kind: "mlp", shape: x }, [
    lin("router", path + ".gate", s.H, E, x, !hash),
    op(hash ? "Token ID → expert IDs" : "√softplus → top-k", { kind: "sm", shape: ["B", "T", k],
      w: hash ? [[path + ".gate.tid2eid", [s.V, k]]] : s.v41 ? [[path + ".gate.bias_vl", [E]]] : [],
      sub: s.v41 ? "影像位置用視覺專用路由偏差" : undefined }),
    par([
      { label: "Routed", c: [gatedMlp(s, x, path + ".experts.{e}", I, names, "Expert", { repeat: E, rvar: "e" })] },
      { label: "Shared", c: [gatedMlp(s, x, path + ".shared_experts", I, names, "Shared Expert")] },
    ]),
    op("正規化路由權重並加權相加", { kind: "ew", shape: x }),
  ]);
}

function engram(s, path, rows, streams) {
  const lookup = ["B", "T", s.engramCols * s.engramHead];
  return grp("Engram", { kind: "emb", shape: streams }, [
    op("Token n-gram → 雜湊查表", { kind: "emb", shape: lookup,
      w: [[path + ".embed.weight", [rows, s.engramHead]]] }),
    lin("wkv", path + ".wkv", lookup[2], s.H * (s.hc + 1), lookup, false),
    op("逐 stream 計算正規化閘門，再加上共享 value", { kind: "ew", shape: streams,
      w: [[path + ".q_weight", [s.hc, s.H]], [path + ".k_weight", [s.hc, s.H]]] }),
  ]);
}

export default {
  id: "deepseek4",
  name: "DeepSeek V4",
  modelTypes: ["deepseek_v4", "deepseek_v41_text"],
  spec(c) {
    const L = c.num_hidden_layers, ratios = c.compress_ratios.slice(0, L);
    return {
      H: c.hidden_size, L, V: c.vocab_size, maxPos: c.max_position_embeddings, tie: false, norm: "rms", eps: c.rms_norm_eps,
      nh: c.num_attention_heads, nkv: 1, hd: c.head_dim, qRank: c.q_lora_rank, rotary: c.qk_rope_head_dim,
      outGroups: c.o_groups, outRank: c.o_lora_rank, indexHeads: c.index_n_heads, indexDim: c.index_head_dim, indexTopk: c.index_topk,
      hc: c.hc_mult, sinkhorn: c.hc_sinkhorn_iters, ropeTheta: c.rope_theta, compressTheta: c.compress_rope_theta,
      act: c.hidden_act, sliding: c.sliding_window, ratios, hashLayers: c.num_hash_layers,
      v41: c.model_type === "deepseek_v41_text",
      kvSources: c.kv_source_layer_ids, indexSources: c.index_source_layer_ids,
      candidateAt: c.candidate_source_layer_id, candidateBlocks: c.candidate_topk_blocks,
      engramRows: c.engram_num_embeddings, engramLayers: c.engram_layer_ids,
      engramCols: (c.engram_max_ngram_size - 1) * c.engram_n_heads, engramHead: c.engram_head_dim,
      layerTypes: ratios.map(r => r ? `compressed_${r}` : "sliding_attention"),
      moe: { E: c.n_routed_experts, k: c.num_experts_per_tok, I: c.moe_intermediate_size, sharedI: c.moe_intermediate_size, router: c.scoring_func },
    };
  },
  build(s) {
    const x = ["B", "T", s.H], streams = ["B", "T", s.hc, s.H], mixed = (2 + s.hc) * s.hc;
    const layer = (key, start, count, index) => {
      const [ratio, hash, kv, ix, candidateMode, rows] = key.split("|"), path = `layers.${index}`;
      const hc = (name, block) => [
        op("mHC 讀取與混合", { kind: "ew", shape: x, sub: `Sinkhorn × ${s.sinkhorn}`,
          w: [[path + ".hc_" + name + "_fn", [mixed, s.hc * s.H]],
            [path + ".hc_" + name + "_base", [mixed]], [path + ".hc_" + name + "_scale", [3]]] }),
        s.v41 && op("用前一子層傳來的 pre-mix 合併 streams", { kind: "ew", shape: x }),
        normGrp(s, "RMSNorm", path + "." + name + "_norm", x), block,
        op("mHC 寫回 residual streams", { kind: "ew", shape: streams }),
      ];
      return grp(s.v41 ? "DeepSeek V4.1 Layer" : "DeepSeek V4 Layer", { kind: "layer", shape: streams, repeat: count, rvar: "i" }, [
        Number(rows) > 0 && engram(s, path + ".engram", Number(rows), streams),
        hc("attn", attention(s, x, path + ".attn", Number(ratio), kv === "true", ix === "true", candidateMode)),
        hc("ffn", feedForward(s, x, path + ".ffn", hash === "true")),
      ]);
    };
    const keys = s.ratios.map((ratio, i) => {
      const base = [ratio, i < s.hashLayers];
      if (!s.v41) return base.join("|");
      const row = s.engramLayers.indexOf(i);
      return [...base, s.kvSources.includes(i), s.indexSources.includes(i),
        i === s.candidateAt ? "write" : i > s.candidateAt ? "read" : "", row < 0 ? 0 : s.engramRows[row]].join("|");
    });
    return root(op("input_ids", { kind: "io", shape: ["B", "T"] }), embedding(s, x, "embed.weight"),
      op("展開 residual streams", { kind: "sh", shape: streams }),
      layerStack(keys, layer, { x: streams, prefix: "layers" }),
      op("mHC 合併 residual streams", { kind: "ew", shape: x,
        w: s.v41 ? undefined : [["hc_head_fn", [s.hc, s.hc * s.H]], ["hc_head_base", [s.hc]], ["hc_head_scale", [1]]] }),
      normGrp(s, "Final RMSNorm", "norm", x), lmHead(s, x, { path: "head.weight" }),
      op("logits", { kind: "io", shape: ["B", "T", s.V] }));
  },
  kv(s) {
    if (s.v41) return makeKv([
      { name: "Sliding KV cache", layers: s.L, elems: s.hd, what: "各層共用 KV head", window: s.sliding },
      ...s.kvSources.map(i => ({ name: `第 ${i + 1} 層共享的壓縮快取`, layers: 1,
        elems: (s.hd + s.indexDim) / s.ratios[i], what: `KV 與索引 key ÷ ${s.ratios[i]}` })),
    ], [], { notes: ["KV cache 以 BF16 統一估算。實際推論可用 FP4 壓縮主 KV。"] });
    return makeKv([
      { name: "Sliding KV cache", layers: s.L, elems: s.hd, what: "共用 KV", window: s.sliding },
      ...[...new Set(s.ratios)].filter(Boolean).map(ratio => {
        const width = s.hd + (ratio === 4 ? s.indexDim : 0);
        return { name: `Compressed KV cache ${ratio}:1`, layers: s.ratios.filter(r => r === ratio).length,
          elems: width / ratio, what: `${width} ? ${ratio}` };
      }),
    ], [], { full: 4 * s.L * s.nh * s.hd });
  },
};
