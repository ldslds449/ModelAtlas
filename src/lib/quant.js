/*
 * 量化：
 *  1. quantInfo(cfg)：讀 config.json 的 quantization_config（GPTQ、AWQ、bitsandbytes、FP8、compressed-tensors、MXFP4…）
 *  2. logicalize(tensors, q, expected)：safetensors 裡量化後的 tensor（qweight + scales + qzeros…）合併回「邏輯上的權重」，
 *     還原原本的 shape，參數量才算得對；每個邏輯權重記錄實際存了哪些 tensor、佔多少 bytes
 *  3. quantizable(name, shape, q)：這個權重會不會被量化（用在沒有 header 時的推算、計算圖上的標記）
 *  4. SCHEMES / estimateWeights：不同量化方式下的權重大小估算
 */
import { prod } from "./format.js";

export const DTYPE_BITS = { BF16: 16, F16: 16, F32: 32, F64: 64, F8_E4M3: 8, F8_E5M2: 8, F8_E8M0: 8, I8: 8, U8: 8, I16: 16, I32: 32, I64: 64, BOOL: 8, F4: 4,
  F6_E2M3: 6, F6_E3M2: 6, F8_E4M3FNUZ: 8, F8_E5M2FNUZ: 8, U16: 16, U32: 32, U64: 64, C64: 64 };
export const bytesOfTensor = t => prod(t.shape) * (DTYPE_BITS[t.dtype] ?? 16) / 8;

/* ModelOpt quantized_layers 的一項 → 格式；MXFP8 每 32 個共用一個 E8M0 scale */
function modeloptFormat({ quant_algo: algo = "", group_size: g }) {
  if (/NVFP4/.test(algo)) return { algo, short: "NVFP4", bits: 4, bpw: 4 + 8 / (g || 16) };
  if (/MXFP8/.test(algo)) return { algo, short: "MXFP8", bits: 8, bpw: 8 + 8 / (g || 32) };
  const bits = /4/.test(algo) ? 4 : 8;
  return { algo, short: algo || "?", bits, bpw: bits };
}

/** 讀 quantization_config；沒有量化回傳 null */
export function quantInfo(cfg) {
  if (!cfg) return null;
  // Mistral params.json（NemoChonk）：routed experts 打包成 MXFP4，其他權重是 BF16
  const qc = cfg.quantization_config || cfg.text_config?.quantization_config || cfg.compression_config
    || (cfg.converted?.PackMxfp4RoutedExperts ? { quant_method: "mxfp4", routed_only: true } : null);
  if (!qc) return null;
  const m = String(qc.quant_method || qc.quant_type || (qc.load_in_4bit || qc.load_in_8bit ? "bitsandbytes" : "unknown")).toLowerCase();
  const skip = [...(qc.modules_to_not_convert || []), ...(qc.exclude_modules || []), ...(qc.llm_int8_skip_modules || []), ...(qc.ignore || []), ...(qc.skip_modules || [])].filter(Boolean);
  const q = { method: m, raw: qc, skip, rows: [] };
  const grpTxt = g => g == null ? "" : g === -1 || g === 0 ? "per-channel" : `group ${g}`;
  if (m === "gptq" || m === "awq") {
    q.bits = qc.bits ?? qc.w_bit ?? 4; q.group = qc.group_size ?? qc.q_group_size ?? 128;
    q.short = `INT${q.bits}`;
    q.label = `${m.toUpperCase()} ${q.bits}-bit · ${grpTxt(q.group)}`;
    q.bpw = q.bits + (q.group > 0 ? (16 + q.bits) / q.group : 0);   // fp16 scale + zero point
    q.rows.push(["方法", m.toUpperCase()], ["權重", `INT${q.bits}（${q.bits * 8 === 32 ? "" : `每個 int32 打包 ${32 / q.bits} 個`}）`], ["分組", grpTxt(q.group)],
      m === "gptq" ? ["act-order", qc.desc_act ? "是（desc_act）" : "否"] : ["zero point", qc.zero_point === false ? "否" : "是"],
      m === "gptq" ? ["對稱", qc.sym === false ? "否" : "是"] : ["kernel", qc.version || "gemm"]);
  } else if (m === "bitsandbytes" || m === "bnb") {
    const four = !!qc.load_in_4bit || qc._load_in_4bit;
    q.bits = four ? 4 : 8; q.method = "bitsandbytes";
    const t = (qc.bnb_4bit_quant_type || "nf4").toUpperCase();
    q.short = four ? t : "INT8";
    q.label = four ? `bitsandbytes ${t}${qc.bnb_4bit_use_double_quant ? " · double quant" : ""}` : "bitsandbytes LLM.int8()";
    q.bpw = four ? 4 + (qc.bnb_4bit_use_double_quant ? 8 / 64 + 32 / (64 * 256) : 32 / 64) : 8;
    q.rows.push(["方法", "bitsandbytes"], ["權重", four ? `${t}（4-bit，每 64 個一組 absmax）` : "INT8（每列一個 scale，離群值用 FP16）"],
      four && ["計算 dtype", qc.bnb_4bit_compute_dtype || "float32"]);
  } else if (m === "fp8" || m === "mxfp8") {   // mxfp8（GLM-5.4）：同樣是 weight_scale_inv，只是每 1×32 個權重共用一個 E8M0 scale
    const b = qc.weight_block_size, mx = m === "mxfp8";
    q.bits = 8; q.short = mx ? "MXFP8" : "FP8";
    q.label = `${mx ? "MXFP8" : "FP8"} ${String(qc.fmt || "e4m3").toUpperCase()}${b ? ` · block ${b.join("×")}` : " · per-tensor"}`;
    q.bpw = 8 + (b ? (qc.scale_fmt === "ue8m0" ? 8 : 32) / (b[0] * b[1]) : 0);
    if (["fp4", "mxfp4"].includes(qc.expert_dtype)) q.expertBpw = 4 + 8 / 32;
    q.rows.push(["方法", mx ? "MXFP8（OCP microscaling）" : "FP8"], ["格式", String(qc.fmt || "e4m3").toUpperCase()], ["scale", b ? `每 ${b.join("×")} 一個` : "每個 tensor 一個"],
      q.expertBpw && ["Routed experts", "FP4 E2M1 · block 32"],
      ["activation", qc.activation_scheme === "static" ? "static FP8" : "dynamic FP8"]);
  } else if (m === "mxfp4") {
    q.bits = 4; q.short = "MXFP4"; q.label = "MXFP4 · block 32"; q.bpw = 4 + 8 / 32;
    q.rows.push(["方法", "MXFP4（OCP microscaling）"], ["權重", "FP4 E2M1，每 32 個共用一個 E8M0 scale"]);
  } else if (m === "modelopt" && qc.quantized_layers) {   // MIXED_PRECISION：逐模組列出格式（Muse-Glimmer-1.5 NVFP4）
    const fmt = new Map(Object.entries(qc.quantized_layers).map(([n, v]) => [n, modeloptFormat(v)]));
    const by = new Map();
    for (const [n, f] of fmt) {
      const g = by.get(f.algo) || by.set(f.algo, { ...f, n: 0, names: new Set() }).get(f.algo);
      g.n++; g.names.add(n.split(".").pop());
    }
    const count = new Map(); for (const f of fmt.values()) count.set(f.short, (count.get(f.short) || 0) + 1);
    const main = [...fmt.values()].find(f => f.short === [...count].sort((a, b) => b[1] - a[1])[0][0]);
    q.short = main.short; q.bits = main.bits; q.bpw = main.bpw;
    q.formatOf = name => fmt.get(name.replace(/\.weight$/, "")) ?? null;
    q.label = `ModelOpt 混合精度 · ${[...count.keys()].join(" + ")}`;
    q.note = "不同模組用不同格式，計算圖上每個權重標的是它自己的格式；下面的表列出每種格式用在哪些模組。沒列出的（norm、bias…）維持原本精度。";
    q.rows.push(["方法", "ModelOpt 混合精度"], ...[...by].map(([algo, g]) => [algo, `${g.n} 個模組（${[...g.names].join("、")}）· ${g.bpw} bits / 權重`]));
  } else if (m === "fractional_q4") {   // Muse-Glimmer-1.5 INT4；模組和分組見 repo 的 packed_quant_config.json
    const g = qc.group_size ?? 256, int4 = { short: "INT4", bpw: 4 + 32 / g };   // 每組一個 FP16 scale + FP16 offset
    const V4 = { short: "INT4", bpw: 4 + 32 / 32 }, V8 = { short: "INT8", bpw: 8 + 16 / 32 };   // 視覺編碼器：group 32
    q.bits = 4; q.group = g; q.short = "INT4"; q.bpw = int4.bpw;
    q.label = `fractional Q4 · INT4 · group ${g}`;
    q.formatOf = name => /\.vision_tower\.layers\.\d+\.(attn\.(q_proj|k_proj|proj)|mlp\.fc1)\.weight$/.test(name) ? V4
      : /\.vision_tower\.layers\.\d+\.(attn\.v_proj|mlp\.fc2)\.weight$/.test(name) ? V8
      : /(^|\.)(embed_tokens|lm_head|fc|[qkvo]_proj|gate_proj|up_proj|down_proj)\.weight$/.test(name) ? int4 : null;
    q.note = `每 ${g} 個權重共用一個 FP16 scale 和一個 FP16 offset（有小數的 zero point），平均 ${int4.bpw} bits / 權重。計算圖上標 INT4 / INT8 的是被量化的權重，norm、bias 等維持原本精度。`;
    q.rows.push(["方法", "fractional Q4（非對稱 INT4）"], ["權重", `INT4 · group ${g}`], ["zero point", "FP16，有小數"],
      qc.vision_encoder && ["視覺編碼器", "Q、K、O、MLP fc1 用 INT4，V、MLP fc2 用 INT8，都是 group 32"]);
  } else if ((m === "modelopt" && /NVFP4/.test(qc.quant_algo || "")) || (m === "modelopt_fp4" && /NVFP4/.test(qc.quant_algo || ""))) {   // modelopt_fp4：LiLiCorr 草稿（W4A16_NVFP4）
    q.bits = 4; q.short = "NVFP4"; q.label = "ModelOpt NVFP4 · block 16"; q.bpw = 4 + 8 / 16;
    q.rows.push(["方法", "ModelOpt NVFP4"], ["權重", "FP4 E2M1，每 16 個共用一個 FP8 scale"]);
  } else if (m === "compressed-tensors" || qc.config_groups) {
    q.method = "compressed-tensors";
    const g = Object.values(qc.config_groups || {})[0] || {}, w = g.weights || {}, a = g.input_activations;
    q.bits = w.num_bits ?? 8; q.group = w.group_size ?? (w.strategy === "channel" ? -1 : null);
    const fl = w.type === "float";
    q.short = fl ? (q.bits === 4 ? "FP4" : "FP8") : `INT${q.bits}`;
    if (fl && q.bits === 4 && q.group === 16) q.short = "NVFP4";
    q.label = `compressed-tensors · W${q.bits}A${a ? a.num_bits : 16} ${fl ? "float" : "int"}${q.group ? " · " + grpTxt(q.group) : w.strategy ? " · " + w.strategy : ""}`;
    q.bpw = q.bits + (q.group > 0 ? (fl ? 8 : 16) / q.group : 0);
    q.rows.push(["方法", "compressed-tensors（llm-compressor）"], ["格式", qc.format || ""], ["權重", `${fl ? "float" : "int"} ${q.bits}-bit · ${w.strategy || ""}${q.group > 0 ? ` · group ${q.group}` : ""}${w.symmetric === false ? " · 非對稱" : ""}`],
      ["activation", a ? `${a.type || ""} ${a.num_bits}-bit · ${a.dynamic ? "dynamic" : "static"}` : "不量化（16-bit）"],
      qc.kv_cache_scheme && ["KV cache", `${qc.kv_cache_scheme.type || ""} ${qc.kv_cache_scheme.num_bits}-bit`]);
    if (qc.kv_cache_scheme) q.kvBits = qc.kv_cache_scheme.num_bits;
  } else {
    q.bits = qc.bits ?? qc.nbits ?? qc.w_bit ?? null;
    q.short = q.bits ? `${q.bits}-bit` : m;
    q.label = `${m}${q.bits ? ` ${q.bits}-bit` : ""}`;
    q.bpw = q.bits ? q.bits + 0.25 : null;
    q.rows.push(["方法", m], q.bits && ["bits", q.bits], ["說明", "這種量化格式沒有專門處理，tensor 以原始形式列出"]);
  }
  if (skip.length) {
    // 逐層列出的清單（FP8 checkpoint 常有幾百個）：層號換成 N 合併成模式，畫面上列模式和次數
    const m = new Map();
    for (const n of skip) { const k = n.replace(/\.\d+(?=\.|$)/g, ".N"); m.set(k, (m.get(k) || 0) + 1); }
    q.skipGroups = [...m].map(([name, n]) => ({ name, n }));
    q.rows.push(["不量化", q.skipGroups.length < skip.length ? `${skip.length} 個模組（${q.skipGroups.length} 種）` : `${skip.length} 個模組`]);
  }
  q.rows = q.rows.filter(r => r && r[1] !== "" && r[1] != null);
  return q;
}

/* 不會被量化的權重：embedding、LM head、norm、router、位置、視覺的 patch embedding… */
const NEVER = /(embed|lm_head|wte\.|wpe\.|position|patch_embed|norm|ngram|\.gate\.weight$|router|\.bias$|class_embedding|A_log|dt_bias|conv1d|\.w_[kv]c$)/i;
const routedExpert = name => /\.experts\.\d+\./.test(name);
/**
 * 名稱有沒有包含任何一條「不量化」規則。有的 checkpoint 逐層列出上千條（hydra-1-flash 有 1509 條），
 * 所以帶層號的規則依「layers.N.」分組，每個權重只比對自己那一層的
 */
function skipped(name, q) {
  if (!q.skipIndex) {
    const general = [], byLayer = new Map();
    for (const raw of q.skip) {
      const s = raw.replace(/^re:/, "").replace(/\.\*$/, "").replace(/^\*|\*$/g, ""), layer = /layers\.\d+\./.exec(s)?.[0];
      if (layer) byLayer.set(layer, [...(byLayer.get(layer) ?? []), s]); else general.push(s);
    }
    Object.defineProperty(q, "skipIndex", { value: { general, byLayer } });
  }
  name = name.replace(/\{L(\d+)(\+i)?\}/, "$1").replace("layers.{i}.", "layers.0.");   // 計算圖上的名稱帶變數：用那一段的第一層去比對
  const { general, byLayer } = q.skipIndex, hit = s => name.includes(s);
  return general.some(hit) || (byLayer.size > 0 && (name.match(/layers\.\d+\./g) ?? []).some(l => byLayer.get(l)?.some(hit)));
}
export function quantizable(name, shape, q) {
  if (!q || !shape || shape.length < 2) return false;
  if (q.formatOf) return !!q.formatOf(name);   // 混合精度：格式本身就列出哪些模組被量化
  if (q.method === "mxfp4") return /\.experts\.(gate_up_proj|down_proj)$|^(?:mtp_)?layers\.\d+\.experts\.\d+\.w[12]\.weight$|^layers\.\d+\.feed_forward\.(up_proj|down_proj)$/.test(name);   // gpt-oss、Ergo
  if (q.method === "modelopt" && q.short === "NVFP4" && name.startsWith("model.llm."))
    return /\.experts\.(w13|w2)_weight$/.test(name);
  if (NEVER.test(name)) return false;
  return !skipped(name, q);
}

/** 被量化的權重實際用的格式 {short, bpw}：混合精度和 FP4 expert 和整個模型的格式不同 */
export function weightFormat(name, q) {
  return q.formatOf?.(name) ?? (q.expertBpw && routedExpert(name) ? { short: "FP4", bpw: q.expertBpw } : { short: q.short, bpw: q.bpw });
}

/* safetensors 裡的「附屬」tensor：scale、zero point、索引…，歸給同一個模組的權重 */
const AUX = [
  [/\.(qzeros|scales|g_idx)$/, n => n.replace(/\.(qzeros|scales|g_idx)$/, ".weight")],
  [/\.weight_(scale|scale_2|scale_inv|zero_point|offset|min|g_idx|shape|global_scale)$/, n => n.replace(/_(scale|scale_2|scale_inv|zero_point|offset|min|g_idx|shape|global_scale)$/, "")],
  [/\.experts\.(gate_up_proj|down_proj)_(scale_inv|activation_scale)$/, n => n.replace(/_(scale_inv|activation_scale)$/, "")],   // Qwen3-VL-MoE、Mistral-Small-4 FP8 的疊合 experts
  [/\.experts\.(w13|w2)_weight_(scale|amax|outer_scale_denominator)$/, n => n.replace(/_(scale|amax|outer_scale_denominator)$/, "")],
  [/\.(scale|qscale_weight)$/, n => n.replace(/\.(scale|qscale_weight)$/, ".weight")],
  [/\.(input_scale|input_global_scale|output_scale|activation_scale|k_scale|v_scale|SCB|weight_format|input_zero_point)$/, n => n.replace(/\.[^.]+$/, ".weight")],
  [/^gpt_neox\.layers\.\d+\.attention\.(bias|masked_bias|rotary_emb\.inv_freq)$/, n => n.split(".").slice(0, 4).join(".") + ".query_key_value.weight"],
  [/^roberta\.embeddings\.position_ids$/, () => "roberta.embeddings.position_embeddings.weight"],
  [/^model\.language_model\.layers\.\d+\.layer_scalar$/, n => n.replace(/\.layer_scalar$/, ".post_feedforward_layernorm.weight")],
  [/^decoder\.block\.0\.layer\.1\.EncDecAttention\.relative_attention_bias\.weight$/, n => n.replace(/\.relative_attention_bias\.weight$/, ".k.weight")],
  [/\.weight\.(absmax|quant_map|nested_absmax|nested_quant_map|quant_state\..*)$/, n => n.replace(/\.weight\..*$/, ".weight")],
  [/\.(input|output)_(max|min)$/, n => n.replace(/\.[^.]+$/, ".linear.weight")],   // Gemma 4 的 clipped linear：輸入 / 輸出的截斷範圍
  [/_scales$/, n => n.replace(/_scales$/, "")],
  [/\.linear_o_group_proj_scale_inv$/, n => n.replace(/_scale_inv$/, "")],   // ERNIE 5.5：這個權重的名稱沒有 .weight
  [/^layers\.\d+\.feed_forward\.(up_proj|down_proj)_scale$/, n => n.replace(/_scale$/, "")],   // Ergo MXFP4 experts 的 E8M0 scale
];
/* 打包過的權重 → 邏輯名稱與還原的 shape */
function unpack(t, q) {
  const n = t.name, sh = t.shape, b = q?.bits || 4;
  if (/\.qweight$/.test(n)) {
    const name = n.replace(/\.qweight$/, ".weight"), per = 32 / b;
    return { name, shape: q?.method === "awq" ? [sh[1] * per, sh[0]] : [sh[1], sh[0] * per] };   // GPTQ：[in/8, out]；AWQ：[in, out/8]
  }
  if (/\.weight_packed$/.test(n)) return { name: n.replace(/_packed$/, ""), shape: [sh[0], sh[1] * (t.dtype === "U8" ? 2 : 32 / b)] };
  if (q?.short === "NVFP4" && t.dtype === "U8" && /\.experts\.(w13|w2)_weight$/.test(n))
    return { name: n, shape: [...sh.slice(0, -1), 2 * sh.at(-1)] };
  if (q?.method === "mxfp4" && t.dtype === "U8" && /^(?:layers\.\d+\.feed_forward\.(up_proj|down_proj)|(?:mtp_)?layers\.\d+\.experts\.\d+\.w[12]\.weight)$/.test(n))   // Ergo：[E, out, in/2]
    return { name: n, shape: [...sh.slice(0, -1), 2 * sh.at(-1)] };
  if (/_blocks$/.test(n)) return { name: n.replace(/_blocks$/, ""), shape: [...sh.slice(0, -2), sh[sh.length - 2] * sh[sh.length - 1] * 2] };
  if (q?.method === "bitsandbytes" && /\.weight$/.test(n) && t.dtype === "U8" && sh.length === 2 && sh[1] === 1) return { name: n, shape: [sh[0] * 2] };
  return null;
}

/**
 * 把 header 的 tensor 清單轉成邏輯權重：
 *   {name, shape（還原後）, dtype（顯示用，例如 INT4）, bytes（含附屬 tensor）, stored:[原始 tensor…], quant:true}
 * expected：模板推算的 {name → shape}，用來還原 bitsandbytes 這類攤平的 shape；tied：config 宣告 embedding 與 LM head 共用權重
 */
export function logicalize(tensors, q, expected = new Map(), tied = false) {
  const out = new Map(), aux = [];
  const storedNames = new Set(tensors.map(t => t.name));
  // MTP 層（有 eh_proj，或 e_proj + h_proj 的那一層）加上 mtp. 前綴，不算進主模型；GLM-5.3-Flash 這類多模態模型在 model.language_model. 底下
  // 大表切成好幾份存（Clef-2 的 n-gram 表：….ngram_embedding.shard_0.weight …）→ 沿第 0 維接回一個
  const shards = new Map();
  tensors = tensors.filter(t => {
    const m = /^(.+)\.shard_\d+\.weight$/.exec(t.name);
    if (!m) return true;
    const name = m[1] + ".weight", o = shards.get(name);
    if (o) { o.shape[0] += t.shape[0]; o.bytes += bytesOfTensor(t); o.stored.push(t); }
    else shards.set(name, { name, dtype: t.dtype, shape: [...t.shape], bytes: bytesOfTensor(t), stored: [t] });
    return false;
  });
  for (const [name, t] of shards) out.set(name, t);
  const draftLayers = new Set(tensors.map(t => /^(model\.(?:language_model\.)?layers\.\d+)\.eh?_proj\.weight$/.exec(t.name)?.[1]).filter(Boolean));
  for (const tensor of tensors) {
    const layer = /^(model\.(?:language_model\.)?layers\.\d+)\./.exec(tensor.name)?.[1];
    const t = draftLayers.has(layer) ? { ...tensor, name: "mtp." + tensor.name } : tensor;
    const a = !expected.has(t.name) && AUX.find(([re, owner]) => re.test(t.name)
      && (!/\.(scale|qscale_weight)$/.test(t.name) || storedNames.has(owner(t.name))));
    if (a) { aux.push([a[1](t.name), t]); continue; }
    const fp4 = q?.expertBpw && t.dtype === "I8" && routedExpert(t.name) && t.shape.length === 2;
    const u = fp4 ? { name: t.name, shape: [t.shape[0], 2 * t.shape[1]] } : unpack(t, q);
    const low = /^(F8_|I8$|U8$|F4)/.test(t.dtype) && t.shape.length >= 2;
    if (u || (q && low)) {
      const name = u ? u.name : t.name;
      const shape = fp4 || ((q?.method === "mxfp4" || q?.short === "NVFP4") && u)
        ? u.shape : expected.get(name) || (u ? u.shape : t.shape);
      out.set(name, { name, shape, dtype: fp4 ? "FP4" : q?.formatOf?.(name)?.short || q?.short || t.dtype, stored: [tensor], bytes: bytesOfTensor(t), quant: true });
    } else out.set(t.name, { ...t, bytes: bytesOfTensor(t), stored: [t] });
  }
  for (const [owner, t] of aux) {
    const o = out.get(owner);
    if (o) { o.stored.push(t); o.bytes += bytesOfTensor(t); }
    else out.set(t.name, { ...t, bytes: bytesOfTensor(t), stored: [t], auxOnly: true });   // 找不到主權重：照原樣列出
  }
  // tied checkpoint 可能仍存兩份相同權重；參數只算一次，實際儲存空間保留兩份。
  if (tied && !expected.has("lm_head.weight")) {
    const head = out.get("lm_head.weight");
    const embedding = [...out.values()].find(t => /\.(embed_tokens|word_embeddings)\.weight$/.test(t.name) && expected.has(t.name));
    if (head && embedding && String(head.shape) === String(embedding.shape)) {
      embedding.stored.push(...head.stored);
      embedding.bytes += head.bytes;
      out.delete(head.name);
    }
  }
  return [...out.values()];
}

/* 估算不同量化方式的權重大小（每個權重的平均 bits，含 scale / zero point） */
export const SCHEMES = [
  { id: "bf16", label: "BF16", bpw: 16 },
  { id: "fp8", label: "FP8（block 128×128）", bpw: 8 + 32 / (128 * 128) },
  { id: "int8", label: "INT8（per-channel）", bpw: 8 },
  { id: "int4", label: "INT4（GPTQ / AWQ，group 128）", bpw: 4 + 20 / 128 },
  { id: "nf4", label: "NF4（bitsandbytes）", bpw: 4 + 8 / 64 + 32 / (64 * 256) },
];
/** list：邏輯權重；回傳 {q: 會被量化的參數, qBytes: 它們用 q 的格式存放的 bytes, rest: 其他參數}；量化通常只作用在 Linear 權重 */
export function splitQuantizable(list, q) {
  const qq = q || { skip: [] };
  let a = 0, b = 0, bytes = 0;
  for (const t of list) { const n = prod(t.shape); if (quantizable(t.name, t.shape, qq)) { a += n; bytes += n * (weightFormat(t.name, qq).bpw ?? 16) / 8; } else b += n; }
  return { q: a, qBytes: bytes, rest: b };
}
