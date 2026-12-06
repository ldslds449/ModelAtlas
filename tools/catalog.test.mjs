import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import { archOf, buildGraph, expectedTensors, toSpec } from "../src/lib/model.js";
import { VARIANTS } from "../src/archs/decoder.js";
import { ENCODERS } from "../src/archs/vision/index.js";
import { logicalize, quantInfo, quantizable } from "../src/lib/quant.js";
import { modalities, pickerFamily, pickerGroup } from "../src/lib/modelData.js";
import { splitTerms, termForLabel } from "../src/lib/glossary.js";
import { walk } from "../src/lib/graph/ir.js";
import { pickWeights, weightSets } from "../src/lib/hf.js";

const preset = id => JSON.parse(fs.readFileSync(new URL(`../models/${id}.json`, import.meta.url)));

test("模型選單依系列篩選，並依世代或子系列分組", () => {
  const qwen = preset("Qwen/Qwen3-VL-8B-Instruct-FP8");
  assert.deepEqual(pickerFamily(qwen.family), { id: "qwen", title: "Qwen" });
  assert.equal(pickerGroup(qwen), "Qwen3 VL");
  assert.equal(pickerGroup(preset("meta-llama/Meta-Llama-3-8B")), "Llama-3");
  assert.equal(pickerGroup(preset("meta-llama/Llama-3.1-8B")), "Llama-3.1");
  assert.equal(pickerGroup(preset("mistralai/Mistral-Small-3.2-24B-Instruct-2506")), "Mistral-Small");
  assert.equal(pickerGroup(preset("mistralai/Mixtral-8x7B-v0.1")), "Mixtral");
  assert.equal(pickerGroup(preset("google/gemma-4-E2B-it")), "Gemma-4");
});

function graphFor(id) {
  const { config } = preset(id);
  const spec = toSpec(config);
  const tensors = new Map(expectedTensors(buildGraph(spec)).map(({ name, shape }) => [name, shape]));
  return { spec, tensors };
}

test("Previously incomplete presets match their text, vision, audio and projector templates", () => {
  const ids = [
    "deepseek-ai/DeepSeek-V3.2", "tencent/Hunyuan-7B-Instruct", "tencent/Hunyuan-A13B-Instruct",
    "allenai/Olmo-3-7B-Instruct", "MiniMaxAI/MiniMax-M1-80k", "MiniMaxAI/MiniMax-M3",
    "thinkingmachines/Inkling", "thinkingmachines/Inkling-2-Small", "thinkingmachines/Inkling-2-Mini",
    "meta-llama/Llama-4-Scout-17B-16E-Instruct", "meta-llama/Llama-4-Maverick-17B-128E-Instruct",
    "google/gemma-4-E2B-it", "google/gemma-4-E4B-it", "google/gemma-4-31B-it", "google/gemma-4-26B-A4B-it",
    "mistralai/Ministral-3-3B-Instruct-2512", "mistralai/Mistral-Small-3.1-24B-Instruct-2503",
    "mistralai/Mistral-Small-3.2-24B-Instruct-2506", "moonshotai/Kimi-K2.5", "moonshotai/Kimi-K2.6",
    "meta-models/Muse-Glimmer-30B",
  ];
  for (const id of ids) {
    const { config } = preset(id);
    const s = toSpec(config);
    assert(s.family !== "decoder" || Object.hasOwn(VARIANTS, s.mt), id);
    assert.deepEqual(s.warnings, [], id);
    if (config.vision_config) assert(s.vis, id);
    if (config.audio_config) assert(s.vis?.audio && ENCODERS.some(e => e.id === s.vis.encoder && e.audio), id);
  }
  const { tensors } = graphFor("thinkingmachines/Inkling-2-Mini");
  assert.deepEqual(tensors.get("model.llm.attn_res.attn_queries.4"), [3, 2304]);
  assert.deepEqual(tensors.get("model.llm.layers.6.controllers.attn.down_weight"), [64, 4608]);
  assert(!tensors.has("model.llm.attn_res.attn_queries.23"));
  assert.deepEqual(graphFor("MiniMaxAI/MiniMax-M3").tensors.get("patch_merge_mlp.linear_1.weight"), [6144, 24576]);
  assert.deepEqual(graphFor("google/gemma-4-E4B-it").tensors.get("model.embed_audio.embedding_projection.weight"), [2560, 1536]);
});

test("T5 uses separate encoder and decoder positions and shares the relative bias across layers", () => {
  const { spec, tensors } = graphFor("google/flan-t5-xl");
  assert.deepEqual(tensors.get("decoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight"), [32, 32]);
  assert(!tensors.has("decoder.block.1.layer.0.SelfAttention.relative_attention_bias.weight"));
  assert.deepEqual(tensors.get("decoder.block.23.layer.1.EncDecAttention.k.weight"), [2048, 2048]);
  assert.equal(archOf(spec).kv(spec).cache[0].layers, 24);
});

test("The current frontier presets keep their distinct attention and multimodal checkpoint paths", () => {
  const deepseek = graphFor("deepseek-ai/DeepSeek-V4.1-Flash-1017");
  assert.deepEqual(deepseek.tensors.get("layers.1.engram.embed.weight"), [384006168, 256]);
  assert(deepseek.tensors.has("layers.2.attn.compressor.wkv.weight"));
  assert(!deepseek.tensors.has("layers.3.attn.compressor.wkv.weight"));
  const glm = graphFor("zai-org/GLM-5.3-Flash");
  assert.deepEqual(glm.tensors.get("model.language_model.layers.0.self_attn.q_conv1d.weight"), [8192, 1, 4]);
  assert.deepEqual(glm.tensors.get("model.language_model.layers.3.self_attn.indexer.index_kpool_compress_ape"), [4, 128]);
  const mistral = graphFor("mistralai/Mistral-Large-4-1T-A52B");
  assert.deepEqual(mistral.tensors.get("layers.1.experts.0.w1.weight"), [6144, 6144]);
  assert.deepEqual(mistral.tensors.get("vision_encoder.patch_conv.weight"), [2048, 3, 14, 14]);
  assert.deepEqual(weightSets(["consolidated.safetensors.index.json"]), [""]);
  assert.equal(pickWeights(["consolidated.safetensors.index.json"]), "consolidated");
  assert.equal(pickWeights(["consolidated.safetensors.index.json", "model.safetensors.index.json"]), "index");
});

test("Mixed DeepSeek checkpoint restores FP4 expert widths without counting scale values as weights", () => {
  const q = quantInfo(preset("deepseek-ai/DeepSeek-V4.1-Flash-1017").config);
  const weight = "layers.2.ffn.experts.0.w1.weight";
  const [t] = logicalize([
    { name: weight, shape: [2304, 2560], dtype: "I8" },
    { name: weight.replace(/\.weight$/, ".scale"), shape: [2304, 160], dtype: "F8_E8M0" },
  ], q);
  assert.deepEqual(t.shape, [2304, 5120]);
  assert.equal(t.dtype, "FP4");
  assert.equal(t.bytes, 2304 * (2560 + 160));
});

test("LFM profiles distinguish convolution, attention and MoE layers", () => {
  const v2 = graphFor("LiquidAI/LFM2-8B-A1B");
  assert.deepEqual(v2.tensors.get("model.layers.0.conv.conv.weight"), [2048, 1, 3]);
  assert.deepEqual(v2.tensors.get("model.layers.2.feed_forward.experts.0.w1.weight"), [1792, 2048]);
  const v3 = graphFor("LiquidAI/LFM3-1.7B");
  assert.deepEqual(v3.tensors.get("model.layers.4.self_attn.gate_proj.weight"), [16, 2048]);
  assert(!v3.tensors.has("model.layers.3.self_attn.q_proj.weight"));
});

test("DeepSeek V2 models the compressed KV and shared RoPE key", () => {
  const { spec, tensors } = graphFor("deepseek-ai/DeepSeek-V2");
  assert.deepEqual(tensors.get("model.layers.0.self_attn.kv_a_proj_with_mqa.weight"), [576, 5120]);
  assert.equal(archOf(spec).kv(spec).perTok, 2 * 60 * 576);
});

test("DeepSeek V4 uses MHC throughout and an indexer only for 4:1 compression", () => {
  const { tensors } = graphFor("deepseek-ai/DeepSeek-V4-Flash");
  assert.deepEqual(tensors.get("layers.0.hc_attn_fn"), [24, 16384]);
  assert.deepEqual(tensors.get("layers.0.ffn.gate.tid2eid"), [129280, 6]);
  assert.deepEqual(tensors.get("layers.2.attn.indexer.compressor.ape"), [4, 256]);
  assert(!tensors.has("layers.3.attn.indexer.compressor.ape"));
});

test("Gemma 4 switches attention dimensions and omits projections for shared KV layers", () => {
  const { spec, tensors } = graphFor("google/gemma-4-E2B-it");
  const prefix = "model.language_model";
  const full = spec.layerTypes.indexOf("full_attention");
  const shared = spec.L - spec.shared;
  assert.deepEqual(tensors.get(`${prefix}.layers.${full}.self_attn.q_proj.weight`), [spec.nh * spec.wideHd, spec.H]);
  assert(tensors.has(`${prefix}.embed_tokens_per_layer.weight`));
  assert(tensors.has(`${prefix}.layers.${shared}.self_attn.q_proj.weight`));
  assert(!tensors.has(`${prefix}.layers.${shared}.self_attn.k_proj.weight`));
});

test("gpt-oss expert tensors agree with the logical MXFP4 checkpoint shape", () => {
  const { tensors } = graphFor("openai/gpt-oss-20b");
  const q = quantInfo(preset("openai/gpt-oss-20b").config);
  const name = "model.layers.0.mlp.experts.gate_up_proj";
  const [w] = logicalize([{ name: name + "_blocks", shape: [32, 5760, 90, 16], dtype: "U8" }], q,
    new Map([[name, [32, 2880, 5760]]]));
  assert.deepEqual(tensors.get(w.name), w.shape);
  assert(quantizable(w.name, w.shape, q));
  for (const p of [name + "_bias", "model.layers.0.self_attn.q_proj.weight", "model.layers.0.mlp.router.weight"])
    assert(!quantizable(p, tensors.get(p), q));
  assert.deepEqual(tensors.get("model.layers.0.self_attn.sinks"), [64]);
});

test("Qwen VL quantized configs retain the vision encoder when defaults are omitted", () => {
  const v2 = graphFor("Qwen/Qwen2-VL-72B-Instruct-AWQ");
  assert.deepEqual(v2.tensors.get("visual.patch_embed.proj.weight"), [1280, 3, 2, 14, 14]);
  const v25 = graphFor("Qwen/Qwen2.5-VL-7B-Instruct-AWQ");
  assert.deepEqual(v25.spec.vis.fullatt, [7, 15, 23, 31]);
  for (let i = 0; i < 32; i++)
    assert.deepEqual(v25.tensors.get(`visual.blocks.${i}.attn.qkv.weight`), [3840, 1280]);
});

test("Gemma 4 audio capability depends on its audio tower", () => {
  assert(modalities(preset("google/gemma-4-E2B-it")).includes("audio"));
  assert(!modalities(preset("google/gemma-4-31B-it")).includes("audio"));
  assert(!modalities(preset("google/gemma-4-26B-A4B-it")).includes("audio"));
});

test("MiniMax M2 uses channel-wide QK norms and original expert checkpoint names", () => {
  const { tensors } = graphFor("MiniMaxAI/MiniMax-M2");
  assert.deepEqual(tensors.get("model.layers.0.self_attn.q_norm.weight"), [6144]);
  assert.deepEqual(tensors.get("model.layers.0.self_attn.k_norm.weight"), [1024]);
  assert.deepEqual(tensors.get("model.layers.0.block_sparse_moe.experts.0.w1.weight"), [1536, 3072]);
});

test("Nemotron distinguishes Mamba-2 weights from MoE and attention", () => {
  const { spec, tensors } = graphFor("nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16");
  assert.deepEqual(tensors.get("backbone.layers.0.mixer.A_log"), [64]);
  assert.deepEqual(tensors.get("backbone.layers.1.mixer.experts.0.up_proj.weight"), [1856, 2688]);
  assert.deepEqual(tensors.get("backbone.layers.5.mixer.q_proj.weight"), [4096, 2688]);
  assert(archOf(spec).kv(spec).stateTotal > 0);
});

test("Architecture glossary links resolve from the nodes of the matching presets", () => {
  const cases = [
    ["deepseek-ai/DeepSeek-V4-Flash", ["compressed-attn", "mhc", "attention-sink"]],
    ["deepseek-ai/DeepSeek-V2", ["mla"]],
    ["google/gemma-4-E2B-it", ["shared-kv", "per-layer-embedding"]],
    ["LiquidAI/LFM3-1.7B", ["short-conv"]],
    ["nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16", ["mamba2"]],
    ["meta-llama/Llama-4-Scout-17B-16E-Instruct", ["nope"]],
    ["openai/gpt-oss-20b", ["attention-sink", "mxfp4"]],
  ];
  for (const [id, terms] of cases) {
    const spec = toSpec(preset(id).config);
    const linked = new Set();
    walk(buildGraph(spec), node => linked.add(termForLabel(node.label, spec)?.id));
    for (const term of terms) assert(linked.has(term), `${id}: ${term}`);
  }
  assert.equal(splitTerms("PLE")[0].term, "per-layer-embedding");
  assert.equal(splitTerms("N-gram Embedding")[0].term, "ngram");
});
