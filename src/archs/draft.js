/*
 * 區塊草稿模型（speculative decoding 的 drafter）：DFlash、DFlash 2、DSpark、LiLiCorr 的 checkpoint。
 * 共同骨架（依 safetensors header）：
 *   目標模型幾層的 hidden 串接 → fc → hidden_norm = 上下文特徵
 *   區塊 = 上一個已確認的 token + (block − 1) 個 [MASK]，查目標模型的 embedding（草稿器通常沒有自己的 embedding）
 *   幾層 Qwen3 式 decoder layer：Q 來自區塊，K / V 來自「上下文 + 區塊」，區塊內雙向 → norm → 目標模型的 LM Head
 * 各方法多出來的部分：
 *   DFlash 2   每層 attention / MLP 前加動態分組卷積（attention_conv / mlp_conv），最後用低秩 candidate_selector 從各位置的 top-k 接出路徑
 *   DSpark     markov_head（低秩 bigram 修正）+ confidence_head（估計前綴能通過幾個）；draft_vocab_size 較小時有自己的 embedding、LM head 與詞表對應
 *   LiLiCorr   DFlash 2 的骨架 + attention sink，加一個 2 層的 lilicorr head：每個位置的 top-K 候選一起處理，輸出 in / out 向量，
 *              相鄰位置用 cosine 配對，greedy 走出最連貫的一條
 * 權重名稱沒有 model. 前綴（fc、hidden_norm、layers.{i}、norm）。
 * DSpark 的區塊有 block_size 個輸入（anchor + 其餘 [MASK]），anchor 位置也會產生一個草稿 token，所以一次草擬 block_size 個；
 *   DFlash 系列（以及 sample_from_anchor = false 的 DSpark）只有 [MASK] 位置產生 token，一次草擬 block_size − 1 個（依 SGLang 的 dspark_config.py）。
 * LFM3 的草稿（Liquid AI）：DFlash 2 / DSpark 的結構相同；DFlash 2 版沿用 LFM 的權重名稱（out_proj、q_layernorm、mlp.w1 / w2 / w3）。
 * Ling 3.3 的 DSpark：attention 是帶輸出 gate 的 MLA，FFN 是 MoE（自己的 expert 數，設定在 dspark_config），權重在 dspark. 底下，
 *   上下文投影叫 target_proj / target_norm，最後的 norm 叫 final_layernorm（依 SGLang 的 ling_v3_dspark.py 和 safetensors header）。
 *   外層 config 照抄目標模型 Ling-3.3-flash；模型檔省略了視覺和量化設定，因為草稿的權重是未量化的 BF16，也不含視覺編碼器。
 * Muse Glimmer 1.0 的草稿（MuseGlimmerAssistantModel）是標準 DFlash，只有上下文投影的名稱不同（encoder.fc、encoder.output_norm_enc）；
 * 它的 config 沒有 vocab_size（embedding 和 LM head 都借目標模型的），圖上用 V 表示。
 */
import { grp, op, par, renamePaths, res, root } from "../lib/graph/ir.js";
import { attnGrp, gatedMlp, layerStack, lin, mlaGrp, moeGrp, normGrp } from "../lib/graph/blocks.js";
import { k } from "../lib/keypointTopics.js";

const KIND = { DFlashDraftModel: "dflash", MuseGlimmerAssistantModel: "dflash", DFlash2DraftModel: "dflash2", DSparkDraftModel: "dspark", Qwen3DSparkModel: "dspark", LiLiCorrDraftModel: "lilicorr",
  DFlash2DraftLfm3: "dflash2", Lfm2DSparkDraftModel: "dspark" };
const NAME = { dflash: "DFlash", dflash2: "DFlash 2", dspark: "DSpark", lilicorr: "LiLiCorr" };
/* Ling 的 DSpark：外層 config 照抄目標模型，草稿自己的設定在 dspark_config */
const isLing = cfg => cfg.dspark_config?.architectures?.[0] === "LingV3ForCausalLMDSparkMLA";
export const draftKind = cfg => isLing(cfg) ? "dspark" : KIND[(cfg.architectures || [])[0]] || null;

/* 參數本身（不是 Linear 的 .weight）：raw(label, 名稱, shape, 輸出 shape, sub) */
const raw = (label, path, shape, out, sub, kind = "mm") => op(label, { kind, shape: out, sub, w: [[path, shape]] });
const linB = (label, path, inD, outD, x) => lin(label, path, inD, outD, x, true);

function lilicorrHead(s, x) {
  const c = s.lilicorr, d = c.d, K = c.topk, S = s.block - 1, B = "B", cand = [B, S, K, d], H = s.H;
  const P = "lilicorr";
  const layer = grp("LiLiCorr Layer", { kind: "layer", shape: cand, repeat: c.layers, rvar: "j", sub: `${c.heads} heads · 所有候選一起看` }, [
    res(normGrp({ norm: "rms", eps: 1e-6 }, "RMSNorm", `${P}.layers.{j}.attn_norm`, cand),
      op("Self-Attention（MHA）", { kind: "attn", shape: cand, sub: `${S}×${K} 個候選互相看 · 位置差 bias`,
        w: [[`${P}.layers.{j}.attn.in_proj_weight`, [3 * d, d]], [`${P}.layers.{j}.attn.in_proj_bias`, [3 * d]],
          [`${P}.layers.{j}.attn.out_proj.weight`, [d, d]], [`${P}.layers.{j}.attn.out_proj.bias`, [d]]] })),
    res(normGrp({ norm: "rms", eps: 1e-6 }, "RMSNorm", `${P}.layers.{j}.mlp_norm`, cand),
      linB("up_proj", `${P}.layers.{j}.mlp.up_proj`, d, c.mlp, cand), op("GELU", { kind: "ew", shape: [B, S, K, c.mlp] }),
      linB("down_proj", `${P}.layers.{j}.mlp.down_proj`, c.mlp, d, [B, S, K, c.mlp])),
  ]);
  return grp("LiLiCorr Head", { kind: "layer", shape: [B, S], sub: `每個位置 top-${K} 候選 · width ${d}` }, [
    op(`每個位置取 top-${K}`, { kind: "sm", shape: [B, S, K], sub: "候選 token、機率、名次" }),
    par([
      { label: "候選 token", c: [lin("token_proj", `${P}.token_proj`, H, d, [B, S, K, H], true)] },
      { label: "位置的 hidden", c: [lin("pass_hidden_proj", `${P}.pass_hidden_proj`, H, d, [B, S, H], true)] },
      { label: "上下文", c: [lin("context_proj", `${P}.context_proj`, H, d, [B, 1, H], true)] },
      { label: "數值特徵", c: [
        op("LayerNorm", { kind: "norm", shape: [B, S, K, c.features], w: [[`${P}.feature_norm.weight`, [c.features]], [`${P}.feature_norm.bias`, [c.features]]] }),
        linB("up_proj", `${P}.feature_mlp.up_proj`, c.features, d, [B, S, K, c.features]), op("GELU", { kind: "ew", shape: cand }),
        linB("down_proj", `${P}.feature_mlp.down_proj`, d, d, cand)] },
    ]),
    raw("+ 名次 / 位置 embedding", `${P}.rank_embedding`, [1, 1, 1, K, d], cand, "相加後成為每個候選的向量", "emb"),
    op("slot_embedding", { kind: "emb", shape: cand, w: [[`${P}.slot_embedding`, [1, 1, S, 1, d]]] }),
    linB("factor_input_proj", `${P}.factor_input_proj`, 3 * d, d, [B, S, K, 3 * d]),
    linB("in_head", `${P}.in_head`, d, d, cand),
    op("位置差 bias", { kind: "ew", shape: [c.heads, 2 * S + 1], sub: "同一位置 / 相對位置各一組，每個 head 一個",
      w: [[`${P}.relative_slot_bias`, [c.heads, 2 * S + 1]], [`${P}.same_slot_bias`, [c.heads]]] }),
    layer,
    normGrp({ norm: "rms", eps: 1e-6 }, "Output RMSNorm", `${P}.output_norm`, cand),
    par([
      { label: "out 向量", c: [linB("out_head", `${P}.out_head`, d, d, cand)] },
      { label: "in 向量（anchor）", c: [normGrp({ norm: "rms", eps: 1e-6 }, "RMSNorm", `${P}.anchor_norm`, cand), linB("anchor_out_head", `${P}.anchor_out_head`, d, d, cand)] },
    ]),
    op("cos(out_i, in_{i+1}) × " + c.scale, { kind: "mm", shape: [B, S - 1, K, K], sub: "相鄰位置的候選兩兩配對打分" }),
    op("greedy 走一條路徑", { kind: "sm", shape: [B, S], sub: "每一步選和上一個候選最搭的 token" }),
  ]);
}

export default {
  id: "draft",
  name: "區塊草稿模型（DFlash / DSpark / LiLiCorr）",
  match: (mt, c, cfg) => !!draftKind(cfg),
  spec(c, cfg, { warnings }) {
    const kind = draftKind(cfg);
    const t = cfg.transformer_layer_config ? { ...cfg.transformer_layer_config, ...Object.fromEntries(Object.entries(cfg).filter(([key]) => key !== "transformer_layer_config")) } : c;
    const dc = { ...(cfg.dspark_config || {}), ...(cfg.dflash_config || {}) };
    const H = t.hidden_size ?? cfg.transformer_layer_config?.hidden_size, L = t.num_hidden_layers ?? cfg.transformer_layer_config?.num_hidden_layers;
    const ling = isLing(cfg), lfm = (cfg.architectures || [])[0] === "DFlash2DraftLfm3";
    const lc = ling ? { ...c, ...dc } : cfg.transformer_layer_config || t;
    const targets = dc.target_layer_ids ?? cfg.target_layer_ids ?? cfg.aux_hidden_state_layer_ids ?? [];
    if (!targets.length) warnings.push("config 沒有 target_layer_ids，看不出要讀目標模型哪幾層。");
    const V = lc.vocab_size ?? "V", dV = cfg.draft_vocab_size ?? V;
    const block = dc.block_size ?? cfg.block_size ?? 8;
    const conv = kind === "dflash2" || kind === "lilicorr";
    const rank = dc.markov_rank ?? cfg.markov_rank ?? 256;
    const s = {
      kind, H, L: ling ? dc.num_hidden_layers : L, V, dV,
      ctxNames: cfg.model_type === "muse_glimmer_assistant" ? ["encoder.fc", "encoder.output_norm_enc"] : ling ? ["target_proj", "target_norm"] : ["fc", "hidden_norm"],
      lfm, prefix: ling ? "dspark." : "", normName: ling ? "final_layernorm" : "norm",
      nh: lc.num_attention_heads, nkv: lc.num_key_value_heads, hd: lc.head_dim ?? H / lc.num_attention_heads,
      I: lc.intermediate_size, act: lc.hidden_act || "silu", norm: "rms", eps: lc.rms_norm_eps ?? lc.norm_eps ?? 1e-6, qkNorm: true, tie: false,
      ropeTheta: lc.rope_parameters?.rope_theta ?? lc.rope_theta ?? cfg.rope_theta ?? 10000, maxPos: lc.max_position_embeddings,
      sliding: lc.use_sliding_window !== false ? (dc.swa_window_size ?? lc.sliding_window) : null,
      layerTypes: ling ? null : lc.layer_types, targets, targetH: cfg.target_hidden_size ?? H, block, mask: dc.mask_token_id ?? cfg.mask_token_id,
      conv: conv ? { k: dc.conv_kernel_size ?? 2, g: dc.conv_group_size ?? 16 } : null,
      drafts: kind === "dspark" && (dc.sample_from_anchor ?? cfg.sample_from_anchor) !== false ? block : block - 1,
      sink: !!(dc.attention_sink_bias ?? cfg.attention_sink_bias),
      selector: kind === "dflash2" ? { rank: dc.selector_rank ?? 256, topk: dc.selector_top_k ?? 16 } : null,
      markov: kind === "dspark" ? { rank } : null,
      confidence: kind === "dspark" && !!(dc.enable_confidence_head ?? cfg.enable_confidence_head ?? dc.use_confidence_head ?? ling),   // Ling 的 config 沒寫開關，checkpoint 有這個 head
      ownHead: !!cfg.has_own_lm_head || dV < V, ownEmbed: !!cfg.has_embed_tokens || dV < V,
      softcap: dc.final_logit_softcapping ?? null,
      lilicorr: kind === "lilicorr" ? { d: dc.lilicorr_hidden_size, layers: dc.lilicorr_num_layers, heads: dc.lilicorr_num_heads,
        mlp: Math.round(dc.lilicorr_hidden_size * (dc.lilicorr_mlp_ratio ?? 2)), topk: dc.lilicorr_candidate_topk, scale: dc.lilicorr_logit_scale, features: 5 } : null,
      verifier: cfg.speculators_config?.verifier?.name_or_path || null,
    };
    // RadixArk/Kimi-K3.1-Dflash2-Preview：attention 換成 MLA（和 Kimi 主模型同一種）
    if (dc.attention_mode === "mla" || lc.kv_lora_rank) s.mla = { qRank: lc.q_lora_rank, kvRank: lc.kv_lora_rank, nope: lc.qk_nope_head_dim, rotary: lc.qk_rope_head_dim, value: lc.v_head_dim };
    if (ling) {
      s.gate = lc.gated_attention_proj_granularity_type ?? null;
      s.moe = { E: lc.num_experts, k: lc.num_experts_per_tok, I: lc.moe_intermediate_size, sharedI: lc.moe_shared_expert_intermediate_size, sharedN: lc.num_shared_experts ?? 1,
        sharedName: ".shared_experts", sharedGate: false, router: lc.score_function ?? "sigmoid", normTopk: lc.norm_topk_prob ?? true,
        nGroup: lc.n_group, topkGroup: lc.topk_group, scale: lc.routed_scaling_factor, auxCoef: null,
        correctionBias: lc.moe_router_enable_expert_bias ?? true, correctionPath: ".gate.expert_bias" };
    }
    s.methodName = NAME[kind];
    return s;
  },
  build(s) {
    const S = s.block, x = ["B", S, s.H], ctx = ["B", "T", s.H], mem = ["B", `T+${S}`, s.H], nT = s.targets.length;
    const convOp = (name, P) => op(name, { kind: "ew", shape: x, sub: `kernel ${s.conv.k} · 每 ${s.conv.g} 維一組 · 權重依輸入動態產生`,
      w: [[`${P}.base_kernel`, [s.conv.k, 2, s.H]], [`${P}.kernel_projection.weight`, [s.H / s.conv.g * s.conv.k * 2, s.H]]] });
    const layer = (type, start, count, idx) => {
      const P = `layers.${idx}`;
      return grp("Draft Layer", { kind: "layer", shape: x, repeat: count, rvar: "i", sub: s.sliding ? `上下文 sliding window ${s.sliding}` : "看全部上下文" }, [
        res(s.conv && convOp("動態卷積（attention 前）", `${P}.attention_conv`), normGrp(s, "RMSNorm", `${P}.input_layernorm`, x),
          op("Concat 上下文 + 區塊", { kind: "sh", shape: mem, sub: "K / V 的輸入" }),
          s.mla ? mlaGrp(s, x, `${P}.self_attn`, { keys: `T+${S}`, outputGate: !!s.gate, gatePerHead: s.gate === "head_wise", gateSub: s.gate === "head_wise" ? "每個 head 一個值" : undefined }) : attnGrp(s, x, { P: `${P}.self_attn`, names: { q: "q_proj", k: "k_proj", v: "v_proj", o: "o_proj" }, rope: true, memory: mem,
            bias: { qkv: false, o: false }, sinks: s.sink, sinkName: "attention_sink_bias",
            mask: ["+ 區塊 mask", `上下文全看${s.sliding ? `（最近 ${s.sliding} 個）` : ""}；區塊內 ${S} 個位置雙向`] })),
        res(s.conv && convOp("動態卷積（MLP 前）", `${P}.mlp_conv`), normGrp(s, "RMSNorm", `${P}.post_attention_layernorm`, x), s.moe ? moeGrp(s, x, `${P}.mlp`) : gatedMlp(s, x, `${P}.mlp`, s.I)),
      ]);
    };
    const logits = ["B", S, s.dV];
    const tail = [];
    if (s.markov) {
      const r = s.markov.rank;
      tail.push(grp("Markov Head", { kind: "mlp", shape: logits, sub: `rank ${r} · 依前一個候選修正下一個位置` }, [
        op("查前一個 token 的向量", { kind: "emb", shape: ["B", S, r], w: [["markov_head.markov_w1.weight", [s.V, r]]] }),
        op("× 詞向量 → bigram logits", { kind: "mm", shape: logits, w: [["markov_head.markov_w2.weight", [s.dV, r]]] }),
        op("加到草稿 logits", { kind: "ew", shape: logits }),
      ]));
      if (s.confidence) tail.push(op("Confidence Head", { kind: "sm", shape: ["B", S], sub: `Linear ${s.H} + ${r} → 1 · sigmoid：這個前綴能通過的機率，決定送幾個去驗證`,
        w: [["confidence_head.proj.weight", [1, s.H + r]], ["confidence_head.proj.bias", [1]]] }));
    }
    if (s.selector) {
      const r = s.selector.rank;
      tail.push(grp("Candidate Selector", { kind: "mlp", shape: ["B", S], sub: `每個位置 top-${s.selector.topk} · rank ${r}` }, [
        op(`每個位置取 top-${s.selector.topk}`, { kind: "sm", shape: ["B", S, s.selector.topk] }),
        lin("hidden_projection", "candidate_selector.hidden_projection", s.H, r, x, false),
        op("前後 token 的低秩相容分數", { kind: "mm", shape: ["B", S, s.selector.topk], sub: "上一步選的 token（predecessor）× 候選（successor）",
          w: [["candidate_selector.predecessor_codebook", [s.V, r]], ["candidate_selector.successor_codebook", [s.V, r]]] }),
        op("逐位置選 token", { kind: "sm", shape: ["B", S], sub: "接出一條連貫的路徑" }),
      ]));
    }
    if (s.lilicorr) tail.push(lilicorrHead(s, x));
    const graph = root(
      par([
        { label: "目標模型", c: [
          op(`第 ${s.targets.join("、")} 層的 hidden`, { kind: "io", shape: ["B", "T", nT * s.targetH], sub: `${nT} 層 × ${s.targetH} 串接` }),
          lin("fc", s.ctxNames[0], nT * s.targetH, s.H, ["B", "T", nT * s.targetH], false),
          normGrp(s, "Hidden RMSNorm", s.ctxNames[1], ctx)] },
        { label: "草稿區塊", c: [
          op("區塊 token", { kind: "io", shape: ["B", S], sub: `上一個確認的 token + ${S - 1} 個 [MASK]` }),
          s.ownEmbed ? op("Token Embedding", { kind: "emb", shape: x, sub: `${s.V} × ${s.H}`, w: [["embed_tokens.weight", [s.V, s.H]]] })
            : op("Token Embedding（目標模型的）", { kind: "emb", shape: x, sub: "共用目標模型的 embedding，不另存" })] },
      ]),
      layerStack(s.layerTypes || Array(s.L).fill("sliding_attention"), layer, { prefix: "layers", x }),
      normGrp(s, "Final RMSNorm", s.normName, x),
      s.ownHead ? op("LM Head", { kind: "emb", shape: logits, sub: `Linear ${s.H} → ${s.dV}${s.dV < s.V ? "（只含常用的 token）" : ""}`, w: [["lm_head.weight", [s.dV, s.H]]] })
        : op("LM Head（目標模型的）", { kind: "emb", shape: logits, sub: "共用目標模型的 LM Head，不另存" }),
      s.dV < s.V && op("草稿詞表 ↔ 完整詞表", { kind: "sh", shape: logits, sub: "d2t / t2d 對照表", w: [["d2t", [s.dV]], ["t2d", [s.V]]] }),
      s.softcap && op("logit soft-cap", { kind: "ew", shape: logits, sub: `${s.softcap} · tanh(x / ${s.softcap})` }),
      ...tail,
      op("草稿 token → 目標模型驗證", { kind: "io", shape: ["B", s.drafts], sub: "目標模型一次 forward 檢查整個區塊" }));
    if (s.lfm) renamePaths(graph, p => p.replace(/\.o_proj\./, ".out_proj.").replace(/\.([qk])_norm\./, ".$1_layernorm.")
      .replace(".mlp.gate_proj.", ".mlp.w1.").replace(".mlp.up_proj.", ".mlp.w3.").replace(".mlp.down_proj.", ".mlp.w2."));
    if (s.prefix) renamePaths(graph, p => s.prefix + p.replace(".self_attn.o_proj.", ".attention.dense.").replace(".self_attn.", ".attention."));
    return graph;
  },
  keyPoints: s => ({
    infer: [
      k("use", `${s.methodName} 草稿器：不能單獨使用，要搭配目標模型${s.verifier ? `（${s.verifier}）` : ""}。一次 forward 草擬 ${s.drafts} 個 token，再由目標模型一次驗證。`),
      k("arch", `讀目標模型第 ${s.targets.join("、")} 層的 hidden，經 fc 壓成 ${s.H} 維當作上下文；${s.ownEmbed || s.ownHead ? "" : "embedding 和 LM Head 都借用目標模型的，"}草稿本身只有 ${s.L} 層。`),
      ...(s.moe ? [k("cost", `草稿層也是 MLA + MoE：每個 token 只用 ${s.moe.E} 個 expert 裡的 ${s.moe.k} 個，加 1 個 shared expert${s.sliding ? `；上下文只看最近 ${s.sliding} 個 token` : ""}。`)] : []),
      ...(s.lilicorr ? [k("arch", `LiLiCorr head 每個位置保留 top-${s.lilicorr.topk} 候選，算出 in / out 向量，相鄰位置用 cosine 配對，greedy 走出最連貫的路徑；不用列舉所有組合。`)] : []),
      ...(s.markov ? [k("arch", `Markov head 用 rank ${s.markov.rank} 的 bigram 依前一個候選修正下一個位置${s.confidence ? "；confidence head 估計前綴能通過幾個，決定送多少去驗證" : ""}。`)] : []),
      ...(s.selector ? [k("arch", `Candidate selector 從每個位置的 top-${s.selector.topk} 中，依前後 token 的低秩相容分數接出一條路徑。`)] : []),
    ],
    train: [k("obj", "訓練時目標模型固定，只訓練草稿器：用目標模型自己生成的回答，讓區塊每個位置預測正確的 token。")],
  }),
};
