/*
 * MAGI-2：影片和聲音一起產生的 diffusion transformer。不是逐字生成，沒有詞表、LM Head 和 KV cache。
 *   - 影片 latent、聲音 latent、文字（文字編碼器的 hidden state）排成同一串 token，一起做雙向 attention
 *   - mm_layers（頭尾各兩層）的 norm 和投影每種模態各有一份權重；疊在同一個 tensor 裡，shape 是 [3 × 輸出, 輸入]
 *   - 其他層是 multi-head MoE：hidden 切成 num_heads 份，每份各自從自己的 num_experts 個 expert 選 top_k 個
 *   - 每個模組外面是 mHC（num_stream 條 residual stream）
 * 官方 config 沒有 model_type 和 torch_dtype，用欄位認；模型檔裡這兩個欄位是補的（精度依 model card）。Sinkhorn 次數、SwiGLU 上限和去噪方式來自官方實作（SandAI-org/MAGI-2 的 inference/model/magi2.py）。
 * 文字編碼器、VAE 和影片 decoder 是另外的模型，不在這個 checkpoint 裡，不畫。
 */
import { grp, op, par, root } from "../lib/graph/ir.js";
import { headSplit, layerStack, lin, normGrp, ropeGrp } from "../lib/graph/blocks.js";
import { k } from "../lib/keypointTopics.js";

const MODES = 3, EACH = "影片、聲音、文字各一份權重", SINKHORN = 20, LIMIT = 7, ALPHA = 1.702;

/** n = 1 或 3 份權重的 Linear（沒有 bias） */
const glin = (label, path, a, b, n, shape) => op(label, { kind: "mm", shape, sub: `Linear ${a} → ${b}${n > 1 ? " · " + EACH : ""}`, w: [[path + ".weight", [n * b, a]]] });
const gnorm = (label, path, shape, n) => {
  const g = normGrp({ norm: "rms", eps: 1e-6 }, label, path, shape);
  if (n > 1) { const last = g.c.at(-1); last.w = [[path + ".weight", [n * shape.at(-1)]]]; last.sub = EACH; }
  return g;
};
const swiglu = shape => op("Clamped SwiGLU", { kind: "ew", shape, sub: `gate × sigmoid(${ALPHA} × gate) × (up + 1)，gate 上限 ${LIMIT}、up 限制在 ±${LIMIT}` });
const glu = (s, title, path, [up, down], I, n) => {
  const x = ["N", s.H];
  return grp(title, { kind: "mlp", shape: x, sub: `SwiGLU · ${s.H} → ${I} → ${s.H}` }, [
    glin("gate_up_proj (合併)", `${path}.${up}`, s.H, 2 * I, n, ["N", 2 * I]), swiglu(["N", I]), glin("down_proj", `${path}.${down}`, I, s.H, n, x)]);
};

/** 一個模組外面包 mHC：從幾條 stream 混出輸入，算完再寫回每一條 */
function hyper(s, path, n, block) {
  const streams = ["N", s.hc, s.H], out = 2 * s.hc + s.hc ** 2;
  return [
    op("mHC 讀取與混合", { kind: "ew", shape: ["N", s.H], sub: `先做 RMSNorm（無權重），再算出讀取、寫回和混合的比例 · Sinkhorn × ${s.sinkhorn}`,
      w: [[path + ".proj.weight", [n * out, s.hc * s.H]], [path + ".bias", [out]]] }),
    block, op("mHC 寫回 residual streams", { kind: "ew", shape: streams })];
}

function attention(s, A, n) {
  const x = ["N", s.H], { nh, nkv, hd } = s, q = nh * hd, kv = nkv * hd, scores = [nh, "N", "N"], out = [nh, "N", hd];
  const branch = (label, heads, norm) => ({ label, c: [headSplit(heads, hd, [1, "N"]),
    norm && gnorm(norm + " (RMSNorm)", `${A}.${norm}`, [1, heads, "N", hd], n), norm && ropeGrp(s, [1, heads, "N", hd]),
    heads < nh && op("repeat_kv", { kind: "sh", shape: [1, nh, "N", hd], sub: `每個 KV head 複製 ${nh / heads} 份` })] });
  return grp("Self-Attention", { kind: "attn", shape: x, sub: `GQA · ${nh} Q / ${nkv} KV heads · head_dim ${hd} · 雙向` }, [
    gnorm("RMSNorm", A + ".pre_norm", x, n),
    glin("linear_qkv (QKV 合併)", A + ".linear_qkv", s.H, q + 2 * kv, n, ["N", q + 2 * kv]),
    op("split → Q, K, V", { kind: "sh", shape: ["N", q], sub: `${q} / ${kv} / ${kv}` }),
    par([branch("Q", nh, "q_norm"), branch("K", nkv, "k_norm"), branch("V", nkv)]),
    op("Q · Kᵀ", { kind: "mm", shape: scores, sub: "attention scores" }), op(`÷ √${hd}`, { kind: "ew", shape: scores }),
    op("不加 causal mask", { kind: "ew", shape: scores, sub: "影片、聲音、文字的 token 都互相看得到，只遮掉 padding" }),
    op("Append attention sink", { kind: "ew", shape: [nh, "N", "N+1"], sub: "每個 head 一個可學習的 logit", w: [[A + ".sinks", [nh]]] }),
    op("softmax", { kind: "sm", shape: [nh, "N", "N+1"] }), op("Drop sink probability", { kind: "sh", shape: scores, sub: "分給 sink 的機率不讀任何內容" }),
    op("· V", { kind: "mm", shape: out }),
    op("× sigmoid(linear_g)", { kind: "ew", shape: out, sub: `每個 head 一個值${n > 1 ? " · " + EACH : ""}`, w: [[A + ".linear_g.weight", [n * nh, s.H]]] }),
    op("合併 attention heads", { kind: "sh", shape: ["N", q] }),
    glin("linear_proj", A + ".linear_proj", q, s.H, n, x)]);
}

function moe(s, M) {
  const x = ["N", s.H], { E, k: top, heads, inner: mid, I, sharedI, scale } = s.moe, d = mid / heads, picked = ["N", heads, top], all = heads * E;
  return grp("MoE", { kind: "mlp", shape: x, sub: `切成 ${heads} 個 head，每個 head 從自己的 ${E} 個 expert 選 ${top} 個` }, [
    gnorm("RMSNorm", M + ".pre_norm", x, MODES),
    par([
      { label: "ROUTED", c: [
        glin("split_linear", M + ".split_linear", s.H, mid, 1, ["N", mid]),
        op(`切成 ${heads} 個 head`, { kind: "sh", shape: ["N", heads, d], sub: `${mid} = ${heads} × ${d}` }),
        op("router", { kind: "mm", shape: ["N", heads, E], sub: `每個 head：Linear ${d} → ${E}`, w: [[M + ".moe_mlp.router.weight", [all, d]]] }),
        op("sigmoid → top-k", { kind: "sm", shape: picked, sub: `每個 head 選 ${top} 個，權重正規化後 × ${scale}；偏差只用於選擇 expert`, w: [[M + ".moe_mlp.router.expert_bias", [all]]] }),
        op("gate_up_proj", { kind: "mm", shape: [...picked, 2 * I], sub: `${heads} × ${E} 個 expert`, w: [[M + ".moe_mlp.W_gate_up", [all, 2 * I, d]]] }),
        swiglu([...picked, I]),
        op("down_proj", { kind: "mm", shape: [...picked, d], w: [[M + ".moe_mlp.W_down", [all, d, I]]] }),
        op("加權相加 → 合併 head", { kind: "ew", shape: ["N", mid] }),
        glin("merge_linear", M + ".merge_linear", mid, s.H, 1, x)] },
      { label: "SHARED", c: [glu(s, "Shared Expert", M, ["shared_gate_up_proj", "shared_down_proj"], sharedI, 1)] },
      { label: "SHARED（依模態）", c: [glu(s, "Shared Expert（影片 / 聲音 / 文字）", M, ["modality_gate_up_proj", "modality_down_proj"], s.moe.modalI, MODES)] },
    ]),
    op("相加", { kind: "ew", shape: x })]);
}

export default {
  id: "magi2",
  name: "MAGI-2（影片 + 聲音 diffusion transformer）",
  match: (mt, c) => mt === "magi2" || !!(c.mm_layers && c.moe_config && c.mhc_config && c.video_in_channels),
  // 這個模型不是語言模型，只有這些術語適用（glossary.js 的 applies）
  terms: ["attention", "gqa", "qknorm", "rope", "attention-sink", "glu", "ffn", "moe", "moe-router", "shared-expert", "fine-grained-moe", "moe-layout", "aux-free-balance", "mhc", "hyper-conn", "residual", "normalization", "rmsnorm", "bf16", "safetensors"],
  spec(c, cfg) {
    const m = c.moe_config, L = c.num_layers, modal = new Set(c.mm_layers), sparse = new Set(m.moe_layers), mid = m.split_merge_intermediate_size ?? c.hidden_size;
    return { H: c.hidden_size, L, I: c.intermediate_size, nh: c.num_heads_q, nkv: c.num_heads_kv, hd: c.head_dim, norm: "rms", eps: 1e-6, act: "silu", tie: false, qkNorm: true, sinks: true, media: true,
      ropeTheta: 10000, ropeSub: c.use_multimodal_rope ? "4 個軸各佔 1/4 維度：文字順序、時間、高、寬" : "3 個軸：時間、高、寬",
      ch: { video: c.video_in_channels, audio: c.audio_in_channels, text: c.text_in_channels }, hc: c.mhc_config.num_stream, sinkhorn: SINKHORN,
      layerTypes: Array.from({ length: L }, (_, i) => modal.has(i) ? "modal_attention" : "joint_attention"),
      ffnTypes: Array.from({ length: L }, (_, i) => sparse.has(i) ? "moe" : "dense"),
      moe: { E: m.num_experts, k: m.top_k, I: m.expert_intermediate_size, heads: m.num_heads, inner: mid, sharedI: m.shared_expert_intermediate_size, modalI: m.modality_specific_expert_intermediate_size,
        sharedN: 1, router: "sigmoid", normTopk: true, nGroup: null, topkGroup: null, scale: m.route_scale, auxCoef: null, correctionBias: true } };
  },
  /** 每種模態各一份的權重，一個 token 只用到其中一份 */
  share: (s, name) => {
    const i = +(/^block\.layers\.(\d+)\./.exec(name)?.[1] ?? -1);
    if (i < 0 || /\.(sinks|bias|expert_bias)$/.test(name)) return 1;
    return s.layerTypes[i] === "modal_attention" || /\.modality_|\.mlp\.pre_norm\./.test(name) ? 1 / MODES : 1;
  },
  build(s) {
    const width = s.hc * s.H, streams = ["N", s.hc, s.H];
    const embed = (label, name, len, d, sub) => ({ label, c: [op(`${label} latent`.replace("文字 latent", "文字特徵"), { kind: "io", shape: [len, d], sub }),
      lin(name, `pre_adapter.${name}`, d, width, [len, d], true)] });
    const layer = (key, start, count, index) => {
      const [type, ffn] = key.split("|"), P = `block.layers.${index}`, n = type === "modal_attention" ? MODES : 1, M = P + ".mlp";
      return grp(n > 1 ? "Modality Layer" : "Shared Layer", { kind: "layer", shape: streams, repeat: count, rvar: "i", sub: n > 1 ? EACH : "三種模態共用權重" }, [
        ...hyper(s, P + ".mhc_attn", n, attention(s, P + ".attention", n)),
        ...hyper(s, P + ".mhc_mlp", n, ffn === "moe" ? moe(s, M) : grp("MLP", { kind: "mlp", shape: ["N", s.H] }, [
          gnorm("RMSNorm", M + ".pre_norm", ["N", s.H], n), glu(s, "SwiGLU", M, ["gate_up_proj", "down_proj"], s.I, n)]))]);
    };
    const head = (label, name, len, d) => ({ label, c: [lin(name, `post_adapter.${name}`, width, d, [len, width], false), op(`${label}的更新方向`, { kind: "io", shape: [len, d] })] });
    return root(
      par([embed("影片", "video_embedder", "Nv", s.ch.video, "還有雜訊的影片，每個時間 × 高 × 寬的位置 1 個 token"),
        embed("聲音", "audio_embedder", "Na", s.ch.audio, "還有雜訊的聲音，每個時間點 1 個 token"),
        embed("文字", "text_embedder", "Nt", s.ch.text, "prompt 經過另一個文字編碼器的輸出")]),
      op("排成同一串 token", { kind: "sh", shape: streams, sub: `N = 所有影片、聲音、文字（和參考素材）的 token 數；每個 token 有 ${s.hc} 條 residual stream` }),
      op("寫入去噪時間", { kind: "sh", shape: streams, sub: "用正弦編碼蓋掉前面幾個 channel，沒有權重" }),
      layerStack(s.layerTypes.map((t, i) => `${t}|${s.ffnTypes[i]}`), layer, { prefix: "block.layers", x: streams }),
      op("RMSNorm（無權重）", { kind: "norm", shape: ["N", width], sub: `${s.hc} 條 stream 接起來` }),
      par([head("影片", "final_linear_video", "Nv", s.ch.video), head("聲音", "final_linear_audio", "Na", s.ch.audio)]),
      op("往乾淨的影片和聲音走一步", { kind: "ew", shape: ["Nv + Na"], sub: "Euler：更新 latent，再跑下一步；最後交給 VAE decoder 還原成畫面和波形" }));
  },
  dims: s => [["hidden", s.H], ["Layers", s.L], ["Attention", `${s.nh} Q / ${s.nkv} KV × ${s.hd}`], ["MoE", `${s.moe.heads} × (${s.moe.E} 選 ${s.moe.k}) · ${s.moe.I}`, `切成 ${s.moe.heads} 個 head，每個 head 有自己的 ${s.moe.E} 個 expert，每次選 ${s.moe.k} 個`],
    ["Residual", `${s.hc} streams`], ["影片 channel", s.ch.video], ["聲音 channel", s.ch.audio]],
  sections: (s, { ffn }) => [
    ["架構", [["模型類別", "Diffusion transformer（影片 + 聲音）"], ["層數", s.L], ["hidden", s.H], ["各模態分開的層", s.layerTypes.map((t, i) => t === "modal_attention" && `第 ${i + 1} 層`).filter(Boolean).join("、")]]],
    ["輸入與輸出", [["影片 latent", `${s.ch.video} channels`], ["聲音 latent", `${s.ch.audio} channels`], ["文字特徵", `${s.ch.text} 維，來自另外的文字編碼器`]]],
    ["Attention", [["類型", `GQA，${s.nh} Q / ${s.nkv} KV，雙向`], ["head_dim", s.hd], ["QK-Norm", "有"], ["位置編碼", s.ropeSub], ["輸出 gate", "每個 head 一個 sigmoid"], ["Attention sink", "每個 head 一個可學習的 logit"]]],
    ["FFN", [...ffn, ["激活", `SwiGLU，數值限制在 ±${LIMIT}`]]],
    ["Residual", [["類型", "mHC"], ["streams", s.hc]]]],
  keyPoints: s => ({ infer: [
    k("use", "一次產生整段影片和配音：從雜訊開始，每一步都處理整串 token，不是逐字生成，所以沒有 KV cache。"),
    k("cost", "官方設定只跑 16 步，而且不用 classifier-free guidance（一般做法每一步要算兩次）。"),
    k("arch", `Multi-head MoE：把向量切成 ${s.moe.heads} 份，每份各自從 ${s.moe.E} 個 expert 選 ${s.moe.k} 個，再合併起來。`),
    k("arch", "頭尾各兩層替影片、聲音、文字各準備一份權重，中間的層共用，只有 norm 和一個 shared expert 分開。"),
    k("ctx", "影片和聲音用同一條時間軸編碼位置，畫面和聲音才對得上。"),
  ], train: [
    k("stable", `Residual 是 ${s.hc} 條 stream 的 mHC，混合矩陣用 Sinkhorn 正規化，訊號不會越疊越大。`),
    k("stable", `SwiGLU 的數值限制在 ±${LIMIT}，避免少數 expert 輸出太大的值。`),
  ] }),
};
