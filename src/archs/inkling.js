import { grp, op, par, res, root } from "../lib/graph/ir.js";
import { embedding, lin, lmHead, normGrp } from "../lib/graph/blocks.js";
import { makeKv } from "../lib/kvcache.js";

const base = "model.llm";

function shortConv(path, x, s, dynamic = false, heads = 0) {
  const width = x.at(-1), kernel = s.kernel;
  return op(dynamic ? "動態 Depthwise Conv1d" : "Depthwise causal Conv1d", { kind: "mm", shape: x,
    w: dynamic ? [[path + ".static_w", [kernel, width]], [path + ".weight_proj", [heads * kernel, s.H]]]
      : [[path + ".weight", [width, 1, kernel]]] });
}

function attention(s, x, p, local) {
  const { H, rel } = s, { nh, nkv, hd } = local ? s.local : s;
  const a = p + ".attn", qWidth = nh * hd, kWidth = nkv * hd;
  const q = ["B", nh, "T", hd], keys = ["B", "T", kWidth], dynamic = s.v2 && !local;
  const scores = ["B", nh, "T", local ? `min(T,${s.sliding})` : "T"];
  const feature = (name, label, width, heads) => {
    const low = name === "k" || name === "v", z = ["B", heads, "T", hd];
    return { label, c: [
      dynamic && normGrp(s, "RMSNorm", p + "." + name + "_input_norm", x),
      lin(label, a + ".w" + name + (low ? "_dv" : "_du"), H, width, x, false),
      low && shortConv(a + "." + name + "_sconv", keys, s, dynamic, nkv),
      op("分成 attention heads", { kind: "sh", shape: z }),
      !s.v2 && name !== "v" && normGrp(s, "RMSNorm", a + "." + name + "_norm", z),
      s.v2 && op(name === "v" ? "無權重 RMSNorm" : "L2 clipping", { kind: "norm", shape: z,
        w: name === "q" ? [[a + ".q_l2_clip.scale", [nh, hd]]] : undefined }),
    ] };
  };
  return grp(local ? "Inkling 局部注意力" : "Inkling 全域注意力", { kind: "attn", shape: x }, [
    par([feature("q", "Q", qWidth, nh), feature("k", "K", kWidth, nkv), feature("v", "V", kWidth, nkv)]),
    lin("相對位置查詢", a + ".wr_du", H, nh * rel, x, false),
    op("投影相對距離分數", { kind: "mm", shape: scores,
      w: [[a + ".rel_logits_proj.proj", [rel, local ? s.sliding : s.extent]],
        ...(s.v2 ? [[a + ".rel_l2_clip.scale", [nh, rel]]] : [])] }),
    op("Q · Kᵀ + 相對距離分數 + 遮罩", { kind: "mm", shape: scores }),
    s.v2 && lin("Attention sink", a + ".attn_sink_proj", H, nh, x, false),
    op("softmax → · V", { kind: "sm", shape: q }),
    s.v2 && lin("輸出閘門", a + ".gate_attn", H, qWidth, x, false),
    s.v2 && op("× sigmoid(gate)", { kind: "ew", shape: q }),
    lin("輸出投影", a + ".wo_ud", qWidth, H, ["B", "T", qWidth], false),
  ]);
}

function feedForward(s, x, p, dense) {
  const H = s.H, { E, I, k, sharedN } = s.moe;
  if (dense) return grp("MLP", { kind: "mlp", shape: x }, [
    lin("w13_dn", p + ".w13_dn", H, 2 * s.I, x, false),
    op("SwiGLU", { kind: "ew", shape: ["B", "T", s.I] }),
    lin("w2_md", p + ".w2_md", s.I, H, ["B", "T", s.I], false),
    s.globalScale && op("縮放輸出", { kind: "ew", shape: x, w: [[p + ".global_scale", [1]]] }),
  ]);
  const experts = (name, count, shared) => {
    const w = shared ? "shared_" : "";
    return grp(name, { kind: "mlp", shape: x }, [
      op("Gate / up projections", { kind: "mm", shape: ["B", "T", shared ? count : k, 2 * I],
        w: [[p + "." + (shared ? "shared_experts" : "experts") + "." + w + "w13_weight", s.v2 ? [count, H, 2 * I] : [count, 2 * I, H]]] }),
      op("SwiGLU", { kind: "ew", shape: ["B", "T", shared ? count : k, I], sub: s.v2 ? "限制 gate 與 up 的幅度" : undefined }),
      op("Down projection", { kind: "mm", shape: x,
        w: [[p + "." + (shared ? "shared_experts" : "experts") + "." + w + "w2_weight", [count, H, I]]] }),
    ]);
  };
  return grp("MoE", { kind: "mlp", shape: x }, [
    lin("Router", p + ".gate", H, E + (s.sharedSink ? sharedN : 0), x, false),
    op("sigmoid → top-k", { kind: "sm", shape: ["B", "T", k],
      w: [s.gateBias && [p + ".gate.bias", [E]], s.globalScale && [p + ".gate.global_scale", [1]]].filter(Boolean) }),
    par([{ label: "Routed", c: [experts("Routed experts", E, false)] },
      sharedN && { label: "Shared", c: [experts("Shared experts", sharedN, true)] }]),
    op("依路由權重加總", { kind: "ew", shape: x }),
  ]);
}

export default {
  id: "inkling", name: "Inkling / Inkling 2",
  modelTypes: ["inkling_mm_model", "inkling2", "inkling2_loop_text"],
  spec(c, cfg) {
    const v2 = cfg.model_type !== "inkling_mm_model", local = new Set(c.local_layer_ids);
    const layerTypes = Array.from({ length: c.num_hidden_layers }, (_, i) => local.has(i) ? "sliding_attention" : "full_attention");
    return { v2, loop: c.loop_config, layerTypes, ffnTypes: layerTypes.map((_, i) => i < (c.dense_mlp_idx ?? 0) ? "dense" : "moe"),
      H: c.hidden_size, V: c.vocab_size, L: c.num_hidden_layers, I: c.dense_intermediate_size ?? c.intermediate_size,
      nh: c.num_attention_heads, nkv: c.num_key_value_heads, hd: c.head_dim, rel: c.d_rel, extent: c.rel_extent,
      local: { nh: c.swa_num_attention_heads, nkv: c.swa_num_key_value_heads, hd: c.swa_head_dim },
      maxPos: c.model_max_length, sliding: c.sliding_window_size, kernel: c.sconv_kernel_size,
      act: "silu", norm: "rms", eps: c.rms_norm_eps, tie: false, softcap: c.final_logit_softcapping,
      embedNorm: c.use_embed_norm ?? v2, globalScale: c.use_global_scale, gateBias: c.use_gate_bias,
      sharedSink: c.shared_expert_sink, blockSize: c.n_layers_per_attn_res_block, unpadded: c.unpadded_vocab_size,
      moe: { E: c.n_routed_experts, I: c.intermediate_size, k: c.num_experts_per_tok,
        sharedN: c.n_shared_experts, sharedI: c.n_shared_experts * c.intermediate_size, router: "sigmoid" } };
  },
  build(s) {
    const x = ["B", "T", s.H], loop = s.loop;
    const residualQuery = (name, i) => op("Attention Residual", { kind: "attn", shape: x,
      sub: `以可訓練查詢合併區塊狀態（每 ${s.blockSize} 層一組）`,
      w: [[
        base + ".attn_res." + (i == null ? "output_query" : name + "_queries." + i),
        name === "attn" && s.layerTypes[i + 1] === "full_attention" ? [3, s.H] : [s.H],
      ]] });
    const layer = i => {
      const p = `${base}.layers.${i}`, local = s.layerTypes[i] === "sliding_attention";
      const core = loop && i >= loop.core_start && i < loop.core_end;
      return grp(local ? "Inkling Decoder Layer（local）" : "Inkling Decoder Layer（global）", { kind: "layer", shape: x }, [
        core && grp("跨輪次狀態閘門", { kind: "ew", shape: x }, ["attn", "k", "v", "mlp"].map(name => {
          const path = p + ".controllers." + name, rank = loop.gate_rank;
          return op(name + " 的低秩保留與增益", { kind: "mm", shape: x, w: [
            [path + ".down_weight", [rank, 2 * s.H]], [path + ".forget_weight", [s.H, rank]], [path + ".gain_weight", [s.H, rank]],
          ] });
        })),
        s.v2 && i > 0 && residualQuery("attn", i - 1),
        res(shortConv(p + ".attn_sconv", x, s),
          (!s.v2 || local) && normGrp(s, "RMSNorm", p + ".attn_norm", x), attention(s, x, p, local)),
        s.v2 && residualQuery("mlp", i),
        res(shortConv(p + ".mlp_sconv", x, s), normGrp(s, "RMSNorm", p + ".mlp_norm", x),
          feedForward(s, x, p + ".mlp", s.ffnTypes[i] === "dense")),
      ]);
    };
    const layers = Array.from({ length: s.L }, (_, i) => layer(i));
    const stack = loop ? [
      ...layers.slice(0, loop.core_start),
      op("跨輪次查詢", { kind: "attn", shape: x, w: [
        [base + ".middle_cycle_cross_pass_queries", [2 * (loop.core_end - loop.core_start), s.H]],
        [base + ".middle_cycle_cross_pass_kv_queries", [2 * (loop.core_end - loop.core_start), s.H]],
      ] }),
      grp("循環核心", { kind: "layer", shape: x, badge: `重用 ${loop.num_passes} 輪`,
        sub: "各輪使用同一套層權重，保留各輪的序列狀態" }, layers.slice(loop.core_start, loop.core_end)),
      ...layers.slice(loop.core_end),
    ] : layers;
    return root(op("input_ids", { kind: "io", shape: ["B", "T"] }), embedding(s, x, base + ".embed.weight"),
      s.embedNorm && normGrp(s, "Embedding RMSNorm", base + ".embed_norm", x),
      stack, s.v2 && residualQuery("output"),
      normGrp(s, "Final RMSNorm", base + ".norm", x), lmHead(s, x, { path: base + ".unembed.weight" }),
      s.softcap && op("logit soft-cap", { kind: "ew", shape: ["B", "T", s.V], sub: `${s.softcap} · tanh(x / ${s.softcap})` }),
      op("logits", { kind: "io", shape: ["B", "T", s.unpadded] }));
  },
  kv(s) {
    const counts = s.layerTypes.reduce((r, type, i) => {
      r[type === "sliding_attention" ? 0 : 1] += s.loop && i >= s.loop.core_start && i < s.loop.core_end ? s.loop.num_passes : 1;
      return r;
    }, [0, 0]);
    return makeKv([
      { name: "局部注意力", layers: counts[0], elems: 2 * s.local.nkv * s.local.hd, what: "K + V", window: s.sliding },
      { name: "全域注意力", layers: counts[1], elems: 2 * s.nkv * s.hd, what: "K + V" },
    ], counts.map((layers, i) => ({ name: i ? "全域Short Convolution" : "局部Short Convolution", layers,
      bytes: 4 * (s.H + (i ? s.nkv * s.hd : s.local.nkv * s.local.hd)) * (s.kernel - 1), what: "BF16 Short Convolution狀態" })));
  },
  sections: s => [
    ["架構", [["層數", s.L], ["hidden", s.H], ["詞表", s.V],
      s.loop && ["循環核心", `第 ${s.loop.core_start + 1} 至 ${s.loop.core_end} 層，共 ${s.loop.num_passes} 輪`]]],
    ["Attention", [["位置資訊", `學習式相對位置分數（每個 head 的查詢維度 ${s.rel}）`],
      ["局部視窗", s.sliding], ["Short Convolution寬度", s.kernel], s.v2 && ["Attention Residual 區塊", `${s.blockSize} 層`]]],
    ["FFN", [["MoE 路由", `${s.moe.E} 選 ${s.moe.k}`], ["Expert 寬度", s.moe.I]]],
  ],
};
