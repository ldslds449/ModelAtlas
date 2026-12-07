import assert from "node:assert/strict";
import test from "node:test";
import { parseGguf, readGguf, NeedMore, ggufSets, defaultGguf, quantTag, ggufQuant, ggufBytes, ggufBaseModel, ggufLogical, ggufConfig, ggufHeader, fileRead, shardCount, GGML_BITS } from "../src/lib/gguf.js";
import { bytesOfTensor } from "../src/lib/quant.js";
import { toSpec, buildGraph, expectedTensors } from "../src/lib/model.js";
import { compareTensors } from "../src/lib/verify.js";

/* 寫一個最小的 GGUF：kv = [[key, type, value]]，tensors = [[name, dims（ggml 順序）, ggml_type]] */
function writeGguf(kv, tensors, version = 3) {
  const out = [];
  const enc = new TextEncoder();
  const u32 = v => { const b = new DataView(new ArrayBuffer(4)); b.setUint32(0, v, true); out.push(new Uint8Array(b.buffer)); };
  const u64 = v => { const b = new DataView(new ArrayBuffer(8)); b.setBigUint64(0, BigInt(v), true); out.push(new Uint8Array(b.buffer)); };
  const f32 = v => { const b = new DataView(new ArrayBuffer(4)); b.setFloat32(0, v, true); out.push(new Uint8Array(b.buffer)); };
  const str = s => { const e = enc.encode(s); u64(e.length); out.push(e); };
  const val = (t, v) => {
    if (t === 8) return str(v);
    if (t === 4) return u32(v);
    if (t === 6) return f32(v);
    if (t === 9) { const [et, xs] = v; u32(et); u64(xs.length); for (const x of xs) val(et, x); return; }
    throw new Error("test writer: type " + t);
  };
  out.push(enc.encode("GGUF")); u32(version); u64(tensors.length); u64(kv.length);
  for (const [k, t, v] of kv) { str(k); u32(t); val(t, v); }
  let off = 0;
  for (const [name, dims, type] of tensors) { str(name); u32(dims.length); for (const d of dims) u64(d); u32(type); u64(off); off += 1024; }
  const n = out.reduce((a, b) => a + b.length, 0), buf = new Uint8Array(n);
  let p = 0; for (const b of out) { buf.set(b, p); p += b.length; }
  return buf;
}

const SAMPLE = writeGguf([
  ["general.architecture", 8, "qwen3"],
  ["general.file_type", 4, 15],
  ["general.base_model.0.repo_url", 8, "https://huggingface.co/Qwen/Qwen3-0.6B"],
  ["qwen3.block_count", 4, 28],
  ["qwen3.rope.freq_base", 6, 1000000],
  ["qwen3.attention.head_count_kv", 9, [4, [8, 8, 4]]],
  ["tokenizer.ggml.tokens", 9, [8, Array.from({ length: 5000 }, (_, i) => "t" + i)]],
], [
  ["token_embd.weight", [1024, 151936], 14],     // Q6_K
  ["blk.0.attn_q.weight", [1024, 2048], 12],     // Q4_K
  ["blk.0.attn_norm.weight", [1024], 0],         // F32
]);

test("GGUF header：metadata、tensor（shape 反轉成 PyTorch 順序）、大陣列只記長度", () => {
  const h = parseGguf(SAMPLE);
  assert.equal(h.version, 3);
  assert.equal(h.meta["general.architecture"], "qwen3");
  assert.equal(h.meta["qwen3.block_count"], 28);
  assert.equal(h.meta["qwen3.rope.freq_base"], 1000000);
  assert.deepEqual(h.meta["qwen3.attention.head_count_kv"], [8, 8, 4]);
  assert.deepEqual(h.meta["tokenizer.ggml.tokens"], { type: "string", length: 5000 });
  assert.deepEqual(h.tensors.map(t => [t.name, t.shape.join("x"), t.dtype]), [
    ["token_embd.weight", "151936x1024", "Q6_K"], ["blk.0.attn_q.weight", "2048x1024", "Q4_K"], ["blk.0.attn_norm.weight", "1024", "F32"]]);
  assert.equal(h.dataStart % 32, 0);
  assert.equal(ggufBaseModel(h.meta), "Qwen/Qwen3-0.6B");
});

test("GGUF header 不完整時丟出 NeedMore；readGguf 一段一段讀到完整", async () => {
  assert.throws(() => parseGguf(SAMPLE.subarray(0, 100)), NeedMore);
  assert.throws(() => parseGguf(new TextEncoder().encode("GGML1234")), /不是 GGUF/);
  const ranges = [];
  const h = await readGguf(async (s, e) => { ranges.push([s, e]); return { buf: SAMPLE.slice(s, e + 1).buffer, total: SAMPLE.length }; }, 64);
  assert.equal(h.tensors.length, 3);
  assert.equal(h.total, SAMPLE.length);
  assert.ok(ranges.length > 1 && ranges.every(([s], i) => i === 0 || s === ranges[i - 1][1] + 1), "接著上一段讀");
  // 伺服器忽略 Range、直接回整個檔案
  const full = await readGguf(async () => ({ buf: SAMPLE.slice().buffer, total: null, full: true }), 64);
  assert.equal(full.tensors.length, 3);
});

test("ggml block 量化的大小（含 scale）", () => {
  assert.equal(GGML_BITS.Q4_K, 4.5);
  assert.equal(GGML_BITS.Q6_K, 6.5625);
  assert.equal(GGML_BITS.Q8_0, 8.5);
  const t = { name: "blk.0.attn_q.weight", shape: [2048, 1024], dtype: "Q4_K" };
  assert.equal(ggufBytes(t), 2048 * 1024 / 256 * 144);
  assert.equal(bytesOfTensor(t), ggufBytes(t));
});

test("GGUF 量化資訊：file_type 名稱、平均 bits、各型別比例", () => {
  const q = ggufQuant(parseGguf(SAMPLE), "Qwen3-0.6B-Q4_K_M.gguf");
  assert.equal(q.method, "gguf");
  assert.equal(q.short, "Q4_K_M");
  const n1 = 151936 * 1024, n2 = 2048 * 1024;
  assert.ok(Math.abs(q.bpw - (n1 * 6.5625 + n2 * 4.5) / (n1 + n2)) < 1e-9);
  assert.deepEqual(q.types.map(t => t.dtype), ["Q6_K", "Q4_K", "F32"]);
});

test("repo 裡的 GGUF 權重組：分片併成一組、略過 mmproj、預設 Q4_K_M", () => {
  const files = ["README.md", "config.json", "mmproj-F16.gguf", "Qwen3-8B-Q8_0.gguf", "Qwen3-8B-Q4_K_M.gguf",
    "BF16/Qwen3-8B-BF16-00002-of-00002.gguf", "BF16/Qwen3-8B-BF16-00001-of-00002.gguf", "Qwen3-8B-UD-IQ2_XXS.gguf"];
  const sets = ggufSets(files);
  assert.deepEqual(sets.map(s => s.key), ["BF16/Qwen3-8B-BF16-00001-of-00002.gguf", "Qwen3-8B-Q4_K_M.gguf", "Qwen3-8B-Q8_0.gguf", "Qwen3-8B-UD-IQ2_XXS.gguf"]);
  assert.deepEqual(sets[0].files, ["BF16/Qwen3-8B-BF16-00001-of-00002.gguf", "BF16/Qwen3-8B-BF16-00002-of-00002.gguf"]);
  assert.equal(sets[0].label, "BF16/Qwen3-8B-BF16.gguf（2 個分片）");
  assert.equal(defaultGguf(sets), "Qwen3-8B-Q4_K_M.gguf");
  assert.equal(quantTag("Qwen3-8B-UD-IQ2_XXS.gguf"), "UD-IQ2_XXS");
  assert.equal(quantTag("model.Q5_K_S.gguf"), "Q5_K_S");
  assert.equal(quantTag("gpt-oss-20b-MXFP4.gguf"), "MXFP4");
});

/* ggufLogical 的輸入：shape 已是 PyTorch 順序（parseGguf 反轉過） */
const T = (name, shape, dtype = "Q4_K") => ({ name, shape, dtype });
const byName = list => Object.fromEntries(list.map(t => [t.name, t]));

test("llama.cpp 名稱換成 Transformers 名稱：依模板的前綴、lm_head、Gemma 的 ffn_norm", () => {
  const exp = new Map([
    ["model.language_model.embed_tokens.weight", [100, 8]], ["lm_head.weight", [100, 8]],
    ["model.language_model.layers.0.self_attn.q_proj.weight", [8, 8]],
    ["model.language_model.layers.0.post_attention_layernorm.weight", [8]],
    ["model.language_model.layers.0.pre_feedforward_layernorm.weight", [8]],
  ]);
  const out = byName(ggufLogical([T("token_embd.weight", [100, 8]), T("output.weight", [100, 8], "Q6_K"), T("blk.0.attn_q.weight", [8, 8]),
    T("blk.0.post_attention_norm.weight", [8], "F32"), T("blk.0.ffn_norm.weight", [8], "F32"), T("blk.0.foo.weight", [3], "F32")], "gemma3", exp));
  assert.ok(out["model.language_model.embed_tokens.weight"] && out["lm_head.weight"] && out["model.language_model.layers.0.self_attn.q_proj.weight"]);
  assert.equal(out["model.language_model.layers.0.pre_feedforward_layernorm.weight"].gguf, "blk.0.ffn_norm.weight");
  assert.equal(out["model.language_model.layers.0.post_attention_layernorm.weight"].gguf, "blk.0.post_attention_norm.weight");
  assert.ok(out["model.language_model.layers.0.foo.weight"], "對不到的放在同一層底下");
  assert.equal(out["lm_head.weight"].quant, true);
  assert.equal(out["model.language_model.layers.0.post_attention_layernorm.weight"].quant, false);
});

test("合併存的 experts 依模板拆開（每個 expert 一個），bytes 平均分；模板是合併的就不拆", () => {
  const raw = T("blk.1.ffn_gate_exps.weight", [4, 16, 8]);
  const per = ggufLogical([raw], "qwen3moe", new Map([["model.layers.1.mlp.experts.0.gate_proj.weight", [16, 8]]]));
  assert.deepEqual(per.map(t => t.name), [0, 1, 2, 3].map(e => `model.layers.1.mlp.experts.${e}.gate_proj.weight`));
  assert.deepEqual(per[0].shape, [16, 8]);
  assert.equal(per[0].split, "experts");
  assert.equal(per.reduce((a, t) => a + t.bytes, 0), ggufBytes(raw));
  assert.ok(per.every(t => t.stored[0] === raw), "共用同一個原始 tensor");
  // Mixtral 的命名
  const mx = ggufLogical([raw], "llama", new Map([["model.layers.1.block_sparse_moe.experts.0.w1.weight", [16, 8]]]));
  assert.equal(mx[3].name, "model.layers.1.block_sparse_moe.experts.3.w1.weight");
  // 舊版 GGUF：每個 expert 各存一個
  const old = ggufLogical([T("blk.1.ffn_down.2.weight", [8, 16])], "llama", new Map([["model.layers.1.block_sparse_moe.experts.0.w2.weight", [8, 16]]]));
  assert.equal(old[0].name, "model.layers.1.block_sparse_moe.experts.2.w2.weight");
  // 模板沒有任何 expert 名稱：照樣拆開
  assert.equal(ggufLogical([raw], "x").length, 4);
  // gpt-oss：模板的 experts 是合併的 3 維權重，bias 是 [E, out]
  const oss = byName(ggufLogical([T("blk.0.ffn_gate_exps.weight", [4, 16, 8]), T("blk.0.ffn_up_exps.weight", [4, 16, 8]), T("blk.0.ffn_gate_exps.bias", [4, 16], "F32"), T("blk.0.ffn_up_exps.bias", [4, 16], "F32")], "gpt-oss",
    new Map([["model.layers.0.mlp.experts.gate_up_proj", [4, 8, 32]], ["model.layers.0.mlp.experts.gate_up_proj_bias", [4, 32]]])));
  assert.deepEqual(oss["model.layers.0.mlp.experts.gate_up_proj"].shape, [4, 8, 32]);
  assert.deepEqual(oss["model.layers.0.mlp.experts.gate_up_proj_bias"].shape, [4, 32]);
});

test("一個 GGUF tensor 拆成好幾個權重 / 好幾個合併回一個 / 去掉的 1 維補回來", () => {
  // attn_qkv → q、k、v（模板是分開的）
  const qkv = ggufLogical([T("blk.0.attn_qkv.weight", [16, 8])], "phi2", new Map([
    ["model.layers.0.self_attn.q_proj.weight", [8, 8]], ["model.layers.0.self_attn.k_proj.weight", [4, 8]], ["model.layers.0.self_attn.v_proj.weight", [4, 8]]]));
  assert.deepEqual(qkv.map(t => [t.name.split(".").at(-2), t.shape.join("x"), t.split]), [["q_proj", "8x8", "fused"], ["k_proj", "4x8", "fused"], ["v_proj", "4x8", "fused"]]);
  // 模板也是合併的（Phi-3）：不拆
  const phi3 = ggufLogical([T("blk.0.attn_qkv.weight", [16, 8]), T("blk.0.ffn_up.weight", [32, 8])], "phi3", new Map([
    ["model.layers.0.self_attn.qkv_proj.weight", [16, 8]], ["model.layers.0.mlp.gate_up_proj.weight", [32, 8]]]));
  assert.deepEqual(phi3.map(t => t.name), ["model.layers.0.self_attn.qkv_proj.weight", "model.layers.0.mlp.gate_up_proj.weight"]);
  // DeepSeek：新版 llama.cpp 把 kv_b 拆成 k_b、v_b → 合併回 kv_b_proj
  const kv = ggufLogical([T("blk.0.attn_k_b.weight", [4, 6, 2], "Q8_0"), T("blk.0.attn_v_b.weight", [4, 3, 6], "Q8_0")], "deepseek2",
    new Map([["model.layers.0.self_attn.kv_b_proj.weight", [20, 6]]]));
  assert.equal(kv.length, 1);
  assert.deepEqual(kv[0].shape, [20, 6]);
  assert.equal(kv[0].stored.length, 2);
  // 同時有 kv_b：k_b、v_b 當成多出來的
  const both = ggufLogical([T("blk.0.attn_kv_b.weight", [20, 6]), T("blk.0.attn_k_b.weight", [4, 6, 2])], "deepseek2",
    new Map([["model.layers.0.self_attn.kv_b_proj.weight", [20, 6]]]));
  assert.deepEqual(both.map(t => t.name), ["model.layers.0.self_attn.kv_b_proj.weight", "model.layers.0.attn_k_b.weight"]);
  // Qwen3-Next：attn_qkv + attn_gate → in_proj_qkvz；沒有 .weight 的 ssm_a；去掉的 1 維
  const nx = byName(ggufLogical([T("blk.0.attn_qkv.weight", [12, 8]), T("blk.0.attn_gate.weight", [4, 8]), T("blk.0.ssm_a", [2], "F32"),
    T("blk.0.ssm_conv1d.weight", [12, 4], "F32"), T("blk.0.ffn_gate_inp_shexp.weight", [8], "F32")], "qwen3next", new Map([
    ["model.layers.0.linear_attn.in_proj_qkvz.weight", [16, 8]], ["model.layers.0.linear_attn.A_log", [2]],
    ["model.layers.0.linear_attn.conv1d.weight", [12, 1, 4]], ["model.layers.0.mlp.shared_expert_gate.weight", [1, 8]]])));
  assert.deepEqual(nx["model.layers.0.linear_attn.in_proj_qkvz.weight"].shape, [16, 8]);
  assert.ok(nx["model.layers.0.linear_attn.A_log"]);
  assert.deepEqual(nx["model.layers.0.linear_attn.conv1d.weight"].shape, [12, 1, 4]);
  assert.deepEqual(nx["model.layers.0.mlp.shared_expert_gate.weight"].shape, [1, 8]);
});

test("本機檔案：用 File 讀 header、合併成 app.header、分片數", async () => {
  const file = new File([SAMPLE], "Qwen3-0.6B-Q4_K_M.gguf");
  const h = ggufHeader([await readGguf(fileRead(file), 64)], [file.name]);
  assert.equal(h.tensors.length, 3);
  assert.equal(h.bytes, SAMPLE.length);
  assert.equal(h.gguf.base, "Qwen/Qwen3-0.6B");
  assert.equal(h.quant.short, "Q4_K_M");
  assert.equal(shardCount("a-00002-of-00005.gguf"), 5);
  assert.equal(shardCount("a.gguf"), 1);
});

test("GGUF metadata 拼出的 config：畫出來的權重和 GGUF 的 tensor 完全對得上（Qwen3-MoE，第 0 層 dense）", () => {
  const A = "qwen3moe", L = 3, H = 64, E = 4;
  const meta = { "general.architecture": A, [`${A}.block_count`]: L, [`${A}.embedding_length`]: H, [`${A}.attention.head_count`]: 4,
    [`${A}.attention.head_count_kv`]: 2, [`${A}.attention.key_length`]: 32, [`${A}.attention.value_length`]: 32, [`${A}.feed_forward_length`]: 96,
    [`${A}.expert_count`]: E, [`${A}.expert_used_count`]: 2, [`${A}.expert_feed_forward_length`]: 48, [`${A}.context_length`]: 4096,
    [`${A}.rope.freq_base`]: 1e6, [`${A}.attention.layer_norm_rms_epsilon`]: 1e-6 };
  const t = [T("token_embd.weight", [500, H]), T("output_norm.weight", [H], "F32"), T("output.weight", [500, H])];
  for (let i = 0; i < L; i++) {
    t.push(T(`blk.${i}.attn_norm.weight`, [H], "F32"), T(`blk.${i}.attn_q.weight`, [128, H]), T(`blk.${i}.attn_k.weight`, [64, H]), T(`blk.${i}.attn_v.weight`, [64, H]),
      T(`blk.${i}.attn_output.weight`, [H, 128]), T(`blk.${i}.attn_q_norm.weight`, [32], "F32"), T(`blk.${i}.attn_k_norm.weight`, [32], "F32"), T(`blk.${i}.ffn_norm.weight`, [H], "F32"));
    if (i === 0) t.push(T("blk.0.ffn_gate.weight", [96, H]), T("blk.0.ffn_up.weight", [96, H]), T("blk.0.ffn_down.weight", [H, 96]));
    else t.push(T(`blk.${i}.ffn_gate_inp.weight`, [E, H], "F32"), T(`blk.${i}.ffn_gate_exps.weight`, [E, 48, H]), T(`blk.${i}.ffn_up_exps.weight`, [E, 48, H]), T(`blk.${i}.ffn_down_exps.weight`, [E, H, 48]));
  }
  const cfg = ggufConfig(meta, t);
  assert.equal(cfg.model_type, "qwen3_moe");
  assert.equal(cfg.vocab_size, 500);
  assert.equal(cfg.tie_word_embeddings, false);
  assert.deepEqual(cfg.mlp_only_layers, [0]);
  const exp = expectedTensors(buildGraph(toSpec(cfg)));
  const r = compareTensors(exp, ggufLogical(t, A, new Map(exp.map(x => [x.name, x.shape]))));
  assert.deepEqual([r.miss.length, r.extra.length, r.bad.length], [0, 0, 0]);
  assert.equal(r.match, exp.length);
  assert.equal(ggufConfig({ "general.architecture": "rwkv7" }, []), null, "不認得的架構");
});
