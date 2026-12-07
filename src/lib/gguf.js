/*
 * GGUF（llama.cpp 的權重格式）：
 *   parseGguf(buf)     解析 header：版本、metadata、tensor 清單；buf 不夠長時丟出 NeedMore
 *   readGguf(read)     read(start, end) → {buf, total}，一段一段讀到 header 完整為止
 *   ggufSets(files)    repo 裡的 GGUF 權重（分片併成一組），mmproj 等附屬檔不算
 *   ggufQuant(h)       量化資訊（和 quant.js 的 quantInfo 同樣的欄位）
 *   ggufLogical(...)   llama.cpp 的 tensor 名稱換成 Transformers 的命名（合併存的 experts 依模板拆開）
 *
 * 檔案結構：
 *   "GGUF" | version u32 | tensor_count u64 | kv_count u64
 *   kv × kv_count：key（string）| value_type u32 | value
 *   tensor info × tensor_count：name（string）| n_dims u32 | dims u64 × n_dims | ggml_type u32 | offset u64
 *   （對齊 general.alignment）| tensor 資料
 * 全部 little-endian；string = 長度 u64 + UTF-8。dims 的順序和 PyTorch 相反（ne[0] 是最內層），讀出來會反轉。
 */

/* ggml 型別：[名稱, 每個 block 幾個數, 每個 block 幾 bytes]（ggml.c 的 type_traits） */
const GGML = {
  0: ["F32", 1, 4], 1: ["F16", 1, 2], 2: ["Q4_0", 32, 18], 3: ["Q4_1", 32, 20],
  6: ["Q5_0", 32, 22], 7: ["Q5_1", 32, 24], 8: ["Q8_0", 32, 34], 9: ["Q8_1", 32, 36],
  10: ["Q2_K", 256, 84], 11: ["Q3_K", 256, 110], 12: ["Q4_K", 256, 144], 13: ["Q5_K", 256, 176],
  14: ["Q6_K", 256, 210], 15: ["Q8_K", 256, 292], 16: ["IQ2_XXS", 256, 66], 17: ["IQ2_XS", 256, 74],
  18: ["IQ3_XXS", 256, 98], 19: ["IQ1_S", 256, 50], 20: ["IQ4_NL", 32, 18], 21: ["IQ3_S", 256, 110],
  22: ["IQ2_S", 256, 82], 23: ["IQ4_XS", 256, 136], 24: ["I8", 1, 1], 25: ["I16", 1, 2],
  26: ["I32", 1, 4], 27: ["I64", 1, 8], 28: ["F64", 1, 8], 29: ["IQ1_M", 256, 56],
  30: ["BF16", 1, 2], 34: ["TQ1_0", 256, 54], 35: ["TQ2_0", 256, 66], 39: ["MXFP4", 32, 17],
};
/** ggml 型別 → 每個數平均幾 bits（含 block 裡的 scale） */
export const GGML_BITS = Object.fromEntries(Object.values(GGML).map(([n, b, s]) => [n, s * 8 / b]));
const FLOAT = new Set(["F32", "F16", "BF16", "F64"]);

/* general.file_type（llama.h 的 llama_ftype）：整個檔案的量化設定名稱 */
const FTYPE = {
  0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1", 10: "Q2_K",
  11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M",
  18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S",
  25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_S", 29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M",
  32: "BF16", 36: "TQ1_0", 37: "TQ2_0", 38: "MXFP4_MOE",
};

export class NeedMore extends Error { constructor(n) { super("need more"); this.need = n; } }

/* 字串陣列（tokenizer 的 tokens、merges）可能有幾十萬項，只記長度；數字陣列（例如每層的 head 數）保留內容 */
const KEEP_ARRAY = 4096;

/**
 * 解析 GGUF header。buf：檔案開頭的 bytes（ArrayBuffer 或 Uint8Array）。
 * 回傳 {version, meta, tensors:[{name, shape, dtype, offset}], dataStart}；不夠長時丟出 NeedMore
 */
export function parseGguf(buf) {
  const u8 = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  const td = new TextDecoder();
  let p = 0;
  const need = n => { if (p + n > u8.byteLength) throw new NeedMore(p + n); };
  const u32 = () => { need(4); const v = dv.getUint32(p, true); p += 4; return v; };
  const u64 = () => { need(8); const v = dv.getBigUint64(p, true); p += 8; return Number(v); };
  const str = () => { const n = u64(); need(n); const s = td.decode(u8.subarray(p, p + n)); p += n; return s; };
  const SCALAR = {
    0: [1, o => dv.getUint8(o)], 1: [1, o => dv.getInt8(o)], 2: [2, o => dv.getUint16(o, true)], 3: [2, o => dv.getInt16(o, true)],
    4: [4, o => dv.getUint32(o, true)], 5: [4, o => dv.getInt32(o, true)], 6: [4, o => dv.getFloat32(o, true)], 7: [1, o => dv.getUint8(o) !== 0],
    10: [8, o => Number(dv.getBigUint64(o, true))], 11: [8, o => Number(dv.getBigInt64(o, true))], 12: [8, o => dv.getFloat64(o, true)],
  };
  const value = t => {
    if (t === 8) return str();
    if (t === 9) {
      const et = u32(), n = u64();
      if (et === 8 || et === 9) {
        const keep = n <= KEEP_ARRAY && et === 8, out = [];
        for (let i = 0; i < n; i++) { const v = value(et); if (keep) out.push(v); }
        return keep ? out : { type: et === 8 ? "string" : "array", length: n };
      }
      const sc = SCALAR[et]; if (!sc) throw new Error(`GGUF：不認得的 array 型別 ${et}`);
      need(n * sc[0]);
      const out = n <= KEEP_ARRAY ? Array.from({ length: n }, (_, i) => sc[1](p + i * sc[0])) : { type: "number", length: n };
      p += n * sc[0];
      return out;
    }
    const sc = SCALAR[t]; if (!sc) throw new Error(`GGUF：不認得的 value 型別 ${t}`);
    need(sc[0]); const v = sc[1](p); p += sc[0]; return v;
  };

  need(4);
  if (td.decode(u8.subarray(0, 4)) !== "GGUF") throw new Error("不是 GGUF 檔（開頭不是 GGUF）");
  p = 4;
  const version = u32();
  if (version < 2 || version > 3) throw new Error(version > 0xffff ? "GGUF 是 big-endian 格式，目前不支援" : `GGUF 版本 ${version} 不支援（只支援 v2、v3）`);
  const nTensors = u64(), nKv = u64();
  const meta = {};
  for (let i = 0; i < nKv; i++) { const k = str(); meta[k] = value(u32()); }
  const tensors = [];
  for (let i = 0; i < nTensors; i++) {
    const name = str(), nd = u32();
    const dims = Array.from({ length: nd }, u64);
    const ti = u32(), offset = u64();
    const g = GGML[ti];
    if (!g) throw new Error(`GGUF：tensor ${name} 的 ggml 型別 ${ti} 不認得`);
    tensors.push({ name, shape: dims.reverse(), dtype: g[0], offset });
  }
  const align = meta["general.alignment"] || 32;
  return { version, meta, tensors, dataStart: Math.ceil(p / align) * align };
}

/** 一個 tensor 實際佔幾 bytes */
export function ggufBytes(t) {
  const g = Object.values(GGML).find(x => x[0] === t.dtype);
  const n = t.shape.reduce((a, b) => a * b, 1);
  return g ? n / g[1] * g[2] : n * 2;
}

/**
 * 讀 header：先讀 first bytes，不夠再接著讀（每次至少加倍），直到 parseGguf 成功。
 * read(start, end) → Promise<{buf: ArrayBuffer, total: 檔案大小或 null, full: 伺服器忽略 Range、回了整個檔案}>（end 含在內，和 HTTP Range 一樣）
 */
export async function readGguf(read, first = 4 << 20) {   // tokenizer 的 tokens / merges 通常讓 header 有 5～10 MB
  let have = new Uint8Array(0), total = null;
  let want = first;
  for (;;) {
    if (total != null && have.byteLength >= total) throw new Error("GGUF header 不完整（檔案已經讀完）");
    const r = await read(have.byteLength, want - 1);
    total = r.total ?? total;
    const add = new Uint8Array(r.buf);
    if (!add.byteLength) throw new Error("GGUF header 不完整");
    // 伺服器忽略 Range 回整個檔案時，從頭取代
    have = r.full ? add : concat(have, add);
    try { return { ...parseGguf(have), total }; }
    catch (e) {
      if (!(e instanceof NeedMore)) throw e;
      if (have.byteLength > 512 * 1024 * 1024) throw new Error("GGUF header 超過 512 MB，不合理");
      want = Math.max(e.need + 1, have.byteLength * 2);
    }
  }
}
/**
 * 一組 GGUF（分片時每片各自 readGguf 的結果）合併成 app.header：{tensors, bytes, shards, gguf:{version, meta, base}, quant}
 * metadata 用第一片的；tensors 依分片順序合併，bytes 是所有分片的實際檔案大小
 */
export function ggufHeader(parts, files) {
  const h = { version: parts[0].version, meta: parts[0].meta, tensors: parts.flatMap(p => p.tensors) };
  return { tensors: h.tensors.map(({ name, shape, dtype }) => ({ name, shape, dtype })),
    bytes: parts.reduce((a, p) => a + (p.total ?? p.dataStart), 0), shards: files.length,
    gguf: { version: h.version, meta: h.meta, base: ggufBaseModel(h.meta) }, quant: ggufQuant(h, files[0]) };
}
/** 本機檔案（File）的 read：給 readGguf 用 */
export const fileRead = file => async (s, e) => ({ buf: await file.slice(s, e + 1).arrayBuffer(), total: file.size });
/** 分片檔名寫的總片數（xxx-00001-of-00003.gguf → 3），不是分片是 1 */
export const shardCount = f => Number(f.match(SHARD)?.[2] ?? 1);

const concat = (a, b) => { const o = new Uint8Array(a.byteLength + b.byteLength); o.set(a); o.set(b, a.byteLength); return o; };

const SHARD = /-(\d{5})-of-(\d{5})\.gguf$/;
/* 不是主模型權重的 GGUF：視覺 / 音訊投影器、MTP 草稿模型、imatrix 等 */
const AUX_FILE = /(^|\/)(mmproj|imatrix)|-mmproj|mmproj-/i;

/**
 * repo 裡的 GGUF 權重組：[{key, files, label, quant}]。
 *   key   代表這一組的路徑（分片時是第一片）
 *   files 這一組的所有檔案（分片依序）
 *   label 顯示用的名稱（分片去掉 -00001-of-0000N）
 *   quant 檔名裡的量化名稱（Q4_K_M、IQ2_XXS、BF16…），沒有是 null
 */
export function ggufSets(files) {
  if (!files) return [];
  const groups = new Map();
  for (const f of files) {
    if (!f.endsWith(".gguf") || AUX_FILE.test(f)) continue;
    const m = f.match(SHARD);
    const base = m ? f.replace(SHARD, ".gguf") : f;
    if (!groups.has(base)) groups.set(base, []);
    groups.get(base).push(f);
  }
  return [...groups].map(([base, fs]) => {
    fs.sort();
    return { key: fs[0], files: fs, label: base + (fs.length > 1 ? `（${fs.length} 個分片）` : ""), quant: quantTag(base) };
  }).sort((a, b) => a.key.localeCompare(b.key));
}
/** 檔名裡的量化名稱 */
export function quantTag(f) {
  const m = f.replace(/^.*\//, "").match(/(?:^|[-_.])((?:UD-)?(?:I?Q\d(?:_[A-Z0-9]+)*|TQ\d_\d|MXFP4(?:_MOE)?|BF16|F16|F32))(?=\.gguf$|[-_.])/i);
  return m ? m[1].toUpperCase() : null;
}
/** 預設讀哪一組：Q4_K_M（最常用）> 名稱有 Q4 的 > 第一個 */
export function defaultGguf(sets) {
  return (sets.find(s => s.quant === "Q4_K_M") || sets.find(s => /Q4/.test(s.quant || "")) || sets[0])?.key ?? null;
}
/** key 所在的那一組 */
export const ggufSetOf = (files, key) => ggufSets(files).find(s => s.key === key) || null;

/**
 * header（readGguf 的結果，多個分片已合併）→ 量化資訊，欄位和 quant.js 的 quantInfo 一樣：
 * {method:"gguf", short, label, bits, bpw, skip, rows, types:[{dtype, params, share}]}
 */
export function ggufQuant(h, fileName = "") {
  const ft = h.meta["general.file_type"];
  const byType = new Map();
  let n2 = 0, b2 = 0, nAll = 0;
  for (const t of h.tensors) {
    const n = t.shape.reduce((a, b) => a * b, 1);
    nAll += n;
    byType.set(t.dtype, (byType.get(t.dtype) || 0) + n);
    if (t.shape.length >= 2) { n2 += n; b2 += n * GGML_BITS[t.dtype]; }
  }
  const types = [...byType].sort((a, b) => b[1] - a[1]).map(([dtype, params]) => ({ dtype, params, share: params / (nAll || 1) }));
  const short = (ft != null && FTYPE[ft]) || quantTag(fileName) || types[0]?.dtype || "GGUF";
  const bpw = n2 ? b2 / n2 : 16;
  const quantized = types.some(t => !FLOAT.has(t.dtype));
  const pct = x => x >= 0.995 ? "100%" : x < 0.01 ? "<1%" : `${Math.round(x * 100)}%`;
  const rows = [
    ["方法", `GGUF v${h.version}（llama.cpp）`],
    ["量化類型", short + (ft == null ? "" : `（file_type ${ft}）`)],
    ["平均", `${bpw.toFixed(2)} bits / 權重（2 維以上的 tensor）`],
    ["組成", types.slice(0, 6).map(t => `${t.dtype} ${pct(t.share)}`).join(" · ") + (types.length > 6 ? ` 等 ${types.length} 種` : "")],
    h.meta["quantize.imatrix.file"] != null && ["imatrix", `有（${h.meta["quantize.imatrix.dataset"] || h.meta["quantize.imatrix.file"]}）`],
    h.meta["general.architecture"] && ["llama.cpp 架構", h.meta["general.architecture"]],
  ].filter(Boolean);
  return { method: "gguf", short, label: `GGUF ${short}`, bits: Math.round(bpw), bpw, skip: [], rows, types, quantized };
}

/** GGUF metadata 裡記錄的原始模型（Hugging Face repo id），沒有是 null */
export function ggufBaseModel(meta) {
  for (const k of ["general.base_model.0.repo_url", "general.source.url", "general.source.huggingface.repository"]) {
    const v = meta[k];
    const m = typeof v === "string" && v.match(/^(?:https?:\/\/huggingface\.co\/)?([\w.-]+\/[\w.-]+)\/?$/);
    if (m) return m[1];
  }
  return null;
}

/* ───────────── llama.cpp 名稱 → Transformers 名稱 ─────────────
 * 參考 llama.cpp gguf-py/gguf/tensor_mapping.py（反過來查）。每一項是候選清單，依序挑第一個在模板裡存在的；
 * 候選是陣列時代表 GGUF 把好幾個權重合成一個（例如 attn_qkv → q/k/v），依模板的 shape 沿第 0 維切開。
 * 好幾個 GGUF tensor 對到同一個名稱時（例如新版 llama.cpp 把 DeepSeek 的 kv_b 拆成 k_b、v_b）合併回一個。
 */
const LAYER = {
  attn_norm: ["input_layernorm"],
  attn_q: ["self_attn.q_proj"], attn_k: ["self_attn.k_proj"], attn_v: ["self_attn.v_proj"], attn_output: ["self_attn.o_proj"],
  attn_qkv: ["self_attn.qkv_proj", ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"], "linear_attn.in_proj_qkvz", "linear_attn.in_proj_qkv"],
  attn_q_norm: ["self_attn.q_norm"], attn_k_norm: ["self_attn.k_norm"],
  // MLA（DeepSeek V2 / V3、Kimi K2）
  attn_q_a: ["self_attn.q_a_proj"], attn_q_a_norm: ["self_attn.q_a_layernorm"], attn_q_b: ["self_attn.q_b_proj"],
  attn_kv_a_mqa: ["self_attn.kv_a_proj_with_mqa"], attn_kv_a_norm: ["self_attn.kv_a_layernorm"],
  attn_kv_b: ["self_attn.kv_b_proj"], attn_k_b: ["self_attn.kv_b_proj"], attn_v_b: ["self_attn.kv_b_proj"],
  // Gated DeltaNet（Qwen3-Next、Qwen3.5）：llama.cpp 把 in_proj_qkvz 拆成 attn_qkv + attn_gate，這裡合併回去
  attn_gate: ["linear_attn.in_proj_qkvz", "linear_attn.in_proj_z"],
  ssm_ba: ["linear_attn.in_proj_ba"], ssm_beta: ["linear_attn.in_proj_b"], ssm_alpha: ["linear_attn.in_proj_a"],
  ssm_conv1d: ["linear_attn.conv1d"], ssm_norm: ["linear_attn.norm"], ssm_out: ["linear_attn.out_proj"],
  ffn_norm: ["post_attention_layernorm"],
  post_attention_norm: ["post_attention_layernorm"], post_ffw_norm: ["post_feedforward_layernorm"],
  ffn_gate: ["mlp.gate_proj"], ffn_up: ["mlp.up_proj", "mlp.gate_up_proj"], ffn_down: ["mlp.down_proj"],
  // MoE：router、shared expert
  ffn_gate_inp: ["mlp.gate", "block_sparse_moe.gate", "mlp.router"],
  ffn_gate_shexp: ["mlp.shared_experts.gate_proj", "mlp.shared_expert.gate_proj"],
  ffn_up_shexp: ["mlp.shared_experts.up_proj", "mlp.shared_expert.up_proj"],
  ffn_down_shexp: ["mlp.shared_experts.down_proj", "mlp.shared_expert.down_proj"],
  ffn_gate_inp_shexp: ["mlp.shared_expert_gate"],
};
/* 名稱不是 <模組>.weight / .bias 的 */
const LAYER_FULL = {
  "exp_probs_b.bias": ["mlp.gate.e_score_correction_bias"],
  "attn_sinks.weight": ["self_attn.sinks"],
  "ssm_a": ["linear_attn.A_log"], "ssm_dt.bias": ["linear_attn.dt_bias"],
};
/* 各架構不一樣的地方：Gemma 2 / 3 的 ffn_norm 是 FFN 前的 norm（attention 後的是 post_attention_norm） */
const ARCH = [
  [/^gemma/, { ffn_norm: ["pre_feedforward_layernorm"] }],
];
/* routed experts：GGUF 把同一層的 experts 存成一個 3 維 tensor [E, out, in]；依模板拆成每個 expert 一個，或對到合併的名稱 */
const EXPERTS = {
  ffn_gate_exps: { each: ["mlp.experts.{e}.gate_proj", "block_sparse_moe.experts.{e}.w1"], merged: ["mlp.experts.gate_proj", "mlp.experts.gate_up_proj"] },
  ffn_up_exps: { each: ["mlp.experts.{e}.up_proj", "block_sparse_moe.experts.{e}.w3"], merged: ["mlp.experts.up_proj", "mlp.experts.gate_up_proj"] },
  ffn_down_exps: { each: ["mlp.experts.{e}.down_proj", "block_sparse_moe.experts.{e}.w2"], merged: ["mlp.experts.down_proj"] },
};
const GLOBAL = {
  "token_embd.weight": lm => lm + "embed_tokens.weight",
  "output_norm.weight": lm => lm + "norm.weight",
  "output.weight": (lm, head) => head,
};
const numel = shape => shape.reduce((a, b) => a * b, 1);

/**
 * GGUF tensor（parseGguf 的 tensors）→ 邏輯權重，名稱換成 Transformers 的命名：
 *   {name, shape, dtype, bytes, stored:[原始 tensor…], quant, gguf: 原始名稱, split: "experts" | "fused" | null（從一個 tensor 拆出來的）}
 * arch：general.architecture；expected：模板推算的 Map(name → shape)，用來挑候選名稱、決定拆開 / 合併後的 shape。
 * 對不到的 tensor：在 blk.N 裡的換成 <lm>layers.N.<原名>（核對時會列為多出來的），其他保留原名。
 */
export function ggufLogical(tensors, arch = "", expected = new Map()) {
  const names = [...expected.keys()];
  const lm = names.map(n => /^(.*?)embed_tokens\.weight$/.exec(n)?.[1]).find(x => x != null) ?? "model.";
  const head = names.find(n => /(^|\.)lm_head\.weight$/.test(n)) ?? "lm_head.weight";
  const over = Object.assign({}, ...ARCH.filter(([re]) => re.test(arch)).map(([, o]) => o));
  const has = n => expected.has(n);
  const quant = d => !/^(F32|F16|BF16|F64|I\d+)$/.test(d);
  const out = [];   // [{name, shape, dtype, bytes, raw}]：拆開之後、合併之前
  const put = (name, raw, shape = raw.shape, frac = 1, split = null) => out.push({ name, shape, raw, bytes: ggufBytes(raw) * frac, split });

  const all = new Set(tensors.map(t => t.name));
  for (const t of tensors) {
    const g = GLOBAL[t.name];
    if (g) { put(g(lm, head), t); continue; }
    const m = /^blk\.(\d+)\.(.+?)(?:\.(weight|bias))?$/.exec(t.name);
    if (!m) { put(t.name, t); continue; }
    const L = `${lm}layers.${m[1]}.`, key = m[2], suf = m[3];
    if (!suf) { const f = LAYER_FULL[key]; put(L + (f?.find(c => has(L + c)) ?? f?.[0] ?? key), t); continue; }
    // 舊版 GGUF（例如早期的 Mixtral）每個 expert 各存一個：blk.N.ffn_gate.E.weight
    const pe = /^(ffn_gate|ffn_up|ffn_down)\.(\d+)$/.exec(key);
    if (pe) {
      const each = EXPERTS[pe[1] + "_exps"].each, c = each.find(c => has(L + c.replace("{e}", 0) + "." + suf)) ?? each[0];
      put(L + c.replace("{e}", pe[2]) + "." + suf, t); continue;
    }
    // 同時有 kv_b 和拆開的 k_b / v_b（有些轉檔兩種都留）：kv_b 對到 kv_b_proj，k_b / v_b 當成多出來的
    if ((key === "attn_k_b" || key === "attn_v_b") && all.has(`blk.${m[1]}.attn_kv_b.weight`)) { put(`${L}${key}.${suf}`, t); continue; }
    const full = LAYER_FULL[`${key}.${suf}`];
    if (full) { put(L + (full.find(c => has(L + c)) ?? full[0]), t); continue; }
    const ex = EXPERTS[key];
    if (ex && t.shape.length === (suf === "bias" ? 2 : 3)) {   // bias（gpt-oss）是 [E, out]
      const E = t.shape[0];
      const each = ex.each.find(c => has(L + c.replace("{e}", 0) + "." + suf));
      const merged = !each && ex.merged.flatMap(c => suf === "bias" ? [L + c + ".bias", L + c + "_bias"] : [L + c + ".weight", L + c]).find(has);
      if (merged) put(merged, t);
      else for (let e = 0; e < E; e++) put(L + (each ?? ex.each[0]).replace("{e}", e) + "." + suf, t, t.shape.slice(1), 1 / E, "experts");
      continue;
    }
    const cands = (over[key] || LAYER[key] || []).map(c => Array.isArray(c) ? c.map(x => L + x + "." + suf) : [L + c + "." + suf]);
    const pick = cands.find(c => c.every(has) && (c.length === 1 || c.reduce((a, n) => a + numel(expected.get(n)), 0) === numel(t.shape)));
    if (pick && pick.length > 1) {
      // 一個 GGUF tensor 拆成好幾個權重（例如 qkv → q、k、v），bytes 依參數量分
      const n = numel(t.shape);
      for (const name of pick) put(name, t, expected.get(name), numel(expected.get(name)) / n, "fused");
    } else put(pick?.[0] ?? cands.find(c => c.length === 1)?.[0] ?? `${L}${key}.${suf}`, t);
  }

  // 好幾個 tensor 對到同一個名稱：合併（shape 用模板的，參數量對得上才用；否則沿第 0 維接起來）
  const by = new Map();
  for (const o of out) { if (!by.has(o.name)) by.set(o.name, []); by.get(o.name).push(o); }
  return [...by].map(([name, parts]) => {
    const raws = [...new Set(parts.map(p => p.raw))];
    const dtypes = [...new Set(raws.map(r => r.dtype))];
    let shape = parts[0].shape;
    const e = expected.get(name);
    // GGUF 會去掉大小是 1 的維度（例如 [1, 2048] 存成 [2048]、conv1d 的 [C, 1, K] 存成 [C, K]）：參數量一樣、去掉 1 之後相同就用模板的
    const sq = sh => sh.filter(d => d !== 1).join("x");
    if (parts.length === 1 && e && sq(e) === sq(shape)) shape = e;
    if (parts.length > 1) {
      const n = parts.reduce((a, p) => a + numel(p.shape), 0);
      shape = e && numel(e) === n ? e : [parts.reduce((a, p) => a + p.shape[0], 0), ...parts[0].shape.slice(1)];
    }
    return { name, shape, dtype: dtypes.join("+"), bytes: parts.reduce((a, p) => a + p.bytes, 0), stored: raws, quant: dtypes.some(quant), gguf: raws.map(r => r.name).join(", "), split: parts[0].split };
  });
}

/* ───────────── GGUF metadata → config.json ─────────────
 * repo 沒有可用的 config.json、也找不到原始模型的 config 時，用 GGUF metadata（llama.cpp 轉檔時從 config 抄過來的）拼一份。
 * metadata 沒寫的（哪幾層是 dense / MoE、哪幾層是 linear attention、有沒有 bias）從 tensor 清單判斷。
 * key：general.architecture；value：model_type，或 (metadata, tensor 判斷) → model_type
 */
const ARCH_TYPE = {
  llama: g => g.has("blk.0.ffn_gate_inp.weight") || g.has("blk.0.ffn_gate.0.weight") ? "mixtral" : "llama",
  mistral: "mistral", qwen2: "qwen2", qwen2moe: "qwen2_moe", qwen3: "qwen3", qwen3moe: "qwen3_moe",
  // 多模態模型的語言模型（視覺編碼器在另外的 mmproj 檔）
  qwen2vl: "qwen2", qwen3vl: "qwen3", qwen3vlmoe: "qwen3_moe",
  qwen3next: "qwen3_next", qwen35: "qwen3_5_text", qwen35moe: "qwen3_5_moe_text",
  gemma: "gemma", gemma2: "gemma2", gemma3: "gemma3_text", phi3: "phi3",
  deepseek2: (g, get) => get("expert_gating_func") === 2 ? "deepseek_v3" : "deepseek_v2",
  glm4moe: "glm4_moe", "gpt-oss": "gpt_oss", olmo2: "olmo2", granite: "granite", internlm2: "internlm2",
  exaone: "exaone", smollm3: "smollm3", starcoder2: "starcoder2", stablelm: "stablelm", "command-r": "cohere",
};

/**
 * metadata 拼出的 config（只有畫圖需要的欄位）；不認得的架構回傳 null。
 * tensors：parseGguf 的 tensor 清單（判斷 bias、哪幾層是 MoE / linear attention、vocab 大小、有沒有共用 embedding）
 */
export function ggufConfig(meta, tensors) {
  const A = meta["general.architecture"], f = ARCH_TYPE[A];
  if (!f) return null;
  const names = new Map(tensors.map(t => [t.name, t]));
  const has = n => names.has(n);
  const get = k => meta[`${A}.${k}`];
  // 每層一個值的陣列（例如 Qwen3-Next 的 head_count_kv，linear attention 層是 0）：取不是 0 的那個
  const one = v => Array.isArray(v) ? v.find(x => x) ?? v[0] : v;
  const mt = typeof f === "function" ? f(names, get) : f;
  const nextn = get("nextn_predict_layers") || 0;
  const L = get("block_count") - nextn;
  const H = get("embedding_length"), nh = one(get("attention.head_count"));
  const tok = meta["tokenizer.ggml.tokens"];
  const c = {
    model_type: mt, architectures: [],
    hidden_size: H, num_hidden_layers: L, num_attention_heads: nh,
    num_key_value_heads: one(get("attention.head_count_kv")) ?? nh,
    intermediate_size: one(get("feed_forward_length")) || undefined,
    vocab_size: get("vocab_size") ?? names.get("token_embd.weight")?.shape[0] ?? (Array.isArray(tok) ? tok.length : tok?.length),
    max_position_embeddings: get("context_length"),
    rms_norm_eps: get("attention.layer_norm_rms_epsilon") ?? get("attention.layer_norm_epsilon"),
    rope_theta: get("rope.freq_base"),
    tie_word_embeddings: !has("output.weight"),
  };
  const kl = get("attention.key_length");
  if (kl) c.head_dim = kl;
  const rd = get("rope.dimension_count");
  if (rd && kl && rd < kl) c.partial_rotary_factor = rd / kl;
  const scaling = get("rope.scaling.type");
  if (scaling && scaling !== "none") c.rope_scaling = { rope_type: scaling, factor: get("rope.scaling.factor"), original_max_position_embeddings: get("rope.scaling.original_context_length") };
  else if (has("rope_freqs.weight")) c.rope_scaling = { rope_type: "llama3" };
  const sw = get("attention.sliding_window");
  if (sw) c.sliding_window = sw;

  // bias：q 和 o 都有 → attention_bias；只有 q/k/v 有（Qwen2、GLM）交給模板的預設（GLM 要明寫）
  const qb = has("blk.0.attn_q.bias") || has("blk.0.attn_qkv.bias"), ob = has("blk.0.attn_output.bias");
  if (qb && ob) c.attention_bias = true;
  else if (!qb) c.attention_bias = false;
  else if (mt === "glm4_moe") c.attention_bias = true;

  // MoE
  const E = get("expert_count");
  if (E) {
    Object.assign(c, { num_experts: E, num_local_experts: E, n_routed_experts: E, num_experts_per_tok: get("expert_used_count"),
      moe_intermediate_size: get("expert_feed_forward_length") });
    const sh = get("expert_shared_feed_forward_length"), shN = get("expert_shared_count");
    if (sh) c.shared_expert_intermediate_size = sh;
    if (shN) c.n_shared_experts = shN;
    if (get("expert_gating_func") === 2) c.scoring_func = "sigmoid";
    if (get("expert_weights_norm") != null) c.norm_topk_prob = get("expert_weights_norm");
    if (get("expert_weights_scale")) c.routed_scaling_factor = get("expert_weights_scale");
    if (get("expert_group_count")) { c.n_group = get("expert_group_count"); c.topk_group = get("expert_group_used_count"); }
    // 哪幾層是 dense FFN：沒有 router 的層
    const moe = i => has(`blk.${i}.ffn_gate_inp.weight`) || has(`blk.${i}.ffn_gate.0.weight`);
    const lead = get("leading_dense_block_count");
    if (lead) c.first_k_dense_replace = lead;
    const dense = Array.from({ length: L }, (_, i) => i).filter(i => !moe(i) && !(lead && i < lead));
    if (dense.length) c.mlp_only_layers = dense;
    if (mt === "gpt_oss") c.intermediate_size = c.moe_intermediate_size;
  }

  // MLA（DeepSeek V2 / V3、Kimi K2）：新版 llama.cpp 的 key_length 是吸收後的長度，原本的在 *_mla
  if (A === "deepseek2") {
    const k = get("attention.key_length_mla") ?? kl, v = get("attention.value_length_mla") ?? get("attention.value_length");
    Object.assign(c, { q_lora_rank: get("attention.q_lora_rank") || null, kv_lora_rank: get("attention.kv_lora_rank"),
      qk_rope_head_dim: rd, qk_nope_head_dim: k - rd, v_head_dim: v, head_dim: k });
    delete c.partial_rotary_factor;
  }
  // Gemma：GELU、softcap、query 的縮放
  if (/^gemma/.test(A)) {
    c.hidden_activation = "gelu_pytorch_tanh";
    if (kl) c.query_pre_attn_scalar = kl;
    if (get("final_logit_softcapping")) c.final_logit_softcapping = get("final_logit_softcapping");
    if (get("attn_logit_softcapping")) c.attn_logit_softcapping = get("attn_logit_softcapping");
  }
  // gpt-oss：sliding / full attention 交錯
  if (mt === "gpt_oss") c.layer_types = Array.from({ length: L }, (_, i) => i % 2 ? "full_attention" : "sliding_attention");
  // Qwen3-Next / 3.5：Gated DeltaNet 的維度；有 ssm_a 的層是 linear attention
  if (/^qwen3(next|5)/.test(A)) {
    const nv = get("ssm.time_step_rank");
    Object.assign(c, { linear_conv_kernel_dim: get("ssm.conv_kernel"), linear_key_head_dim: get("ssm.state_size"),
      linear_num_key_heads: get("ssm.group_count"), linear_num_value_heads: nv, linear_value_head_dim: get("ssm.inner_size") / nv,
      layer_types: Array.from({ length: L }, (_, i) => has(`blk.${i}.ssm_a`) ? "linear_attention" : "full_attention") });
    if (nextn) c.mtp_num_hidden_layers = nextn;
    if (c.shared_expert_intermediate_size == null && E) c.shared_expert_intermediate_size = names.get("blk.0.ffn_gate_shexp.weight")?.shape[0];
    const sec = get("rope.dimension_sections");
    if (Array.isArray(sec)) c.rope_parameters = { rope_theta: c.rope_theta, partial_rotary_factor: c.partial_rotary_factor, mrope_section: sec.filter(Boolean) };
  }
  for (const k of Object.keys(c)) if (c[k] === undefined || c[k] === null) delete c[k];
  return c;
}
