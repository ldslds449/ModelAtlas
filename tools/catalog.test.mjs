import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import { archOf, buildGraph, expectedTensors, toSpec } from "../src/lib/model.js";
import { VARIANTS } from "../src/archs/decoder.js";
import { ENCODERS } from "../src/archs/vision/index.js";
import { logicalize, quantInfo, quantizable, weightFormat } from "../src/lib/quant.js";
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
  assert.equal(pickerGroup(preset("meta-models/Muse-Glimmer-30B")), "Muse-Glimmer");
  assert.equal(pickerGroup(preset("meta-models/Muse-Glimmer-1.5-30B-INT4")), "Muse-Glimmer-1.5");
  assert.equal(pickerGroup(preset("ibm-granite/granite-vision-5.0-4b")), "Granite Vision");
  assert.equal(pickerGroup(preset("inclusionAI/Ling-3.2-air")), "Ling-3.2");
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
    "meta-models/Muse-Glimmer-30B", "meta-models/Muse-Glimmer-1.5-30B",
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

test("Muse Glimmer 1.0 assistant is a plain DFlash draft with its own context projection names", () => {
  const { spec, tensors } = graphFor("meta-models/Muse-Glimmer-30B-assistant");
  assert.equal(spec.kind, "dflash");
  assert.deepEqual(spec.warnings, []);
  assert.deepEqual(tensors.get("encoder.fc.weight"), [6656, 33280]);
  assert(tensors.has("encoder.output_norm_enc.weight") && !tensors.has("hidden_norm.weight"));
});

test("Muse Glimmer 1.5 draws video pooling and keeps the per-module formats of its quantized checkpoints", () => {
  const labels = id => { const out = []; walk(buildGraph(toSpec(preset(id).config)), n => { if (n.label) out.push(n.label); }); return out; };
  assert(labels("meta-models/Muse-Glimmer-1.5-30B").includes("影片 average pool"));
  assert(!labels("meta-models/Muse-Glimmer-30B").includes("影片 average pool"));

  const lm = "model.language_model.layers.0.", vis = "model.vision_tower.layers.0.";
  const format = (q, name) => quantizable(name, [2, 2], q) ? [weightFormat(name, q).short, weightFormat(name, q).bpw] : null;
  const int4 = quantInfo(preset("meta-models/Muse-Glimmer-1.5-30B-INT4").config);
  const nvfp4 = quantInfo(preset("meta-models/Muse-Glimmer-1.5-30B-NVFP4").config);
  for (const [name, a, b] of [
    ["lm_head.weight", ["INT4", 4.125], ["NVFP4", 4.5]],
    [lm + "self_attn.q_proj.weight", ["INT4", 4.125], ["NVFP4", 4.5]],
    [vis + "mlp.fc1.weight", ["INT4", 5], ["NVFP4", 4.5]],
    [vis + "attn.v_proj.weight", ["INT8", 8.5], ["MXFP8", 8.25]],
    ["model.vision_adapter.fc1.weight", null, null],
  ]) {
    assert.deepEqual(format(int4, name), a, name);
    assert.deepEqual(format(nvfp4, name), b, name);
  }

  // packed codes + FP16 scale + FP16 offset 合併成一個邏輯權重
  const name = lm + "self_attn.o_proj";
  const [w, ...rest] = logicalize([
    { name: name + ".weight_packed", shape: [6656, 2048], dtype: "U8" },
    { name: name + ".weight_scale", shape: [6656, 16], dtype: "F16" },
    { name: name + ".weight_offset", shape: [6656, 16], dtype: "F16" },
  ], int4);
  assert.equal(rest.length, 0);
  assert.deepEqual([w.name, w.shape, w.dtype, w.bytes], [name + ".weight", [6656, 4096], "INT4", 6656 * (2048 + 64)]);
});

test("DiffusionGemma denoises a canvas against the encoder's KV cache and keeps both layer scalars", () => {
  const { spec, tensors } = graphFor("google/diffusiongemma-26B-A4B-it");
  assert.equal(spec.canvas, 256);
  assert.deepEqual(tensors.get("model.decoder.self_conditioning.gate_proj.weight"), [2112, 2816]);
  assert(tensors.has("model.decoder.layers.0.layer_scalar") && tensors.has("model.encoder.language_model.layers.0.layer_scalar"));
  assert(tensors.has("model.encoder.vision_tower.std_bias"));
  assert.equal(termForLabel("Self-Conditioning", spec)?.id, "diffusion-lm");
  // 一般的 Gemma 4 不受影響
  assert(!graphFor("google/gemma-4-31B-it").spec.canvas);
});

test("LongCat-2.5 shares one MoE and one sparse index between the two halves of a layer", () => {
  const { spec, tensors } = graphFor("meituan-longcat/LongCat-2.5");
  assert.deepEqual(tensors.get("model.layers.0.mlp.router.classifier.weight"), [896, 8192]);
  assert(tensors.has("model.layers.37.mlp.experts.767.up_proj.weight") && !tensors.has("model.layers.0.mlp.experts.768.up_proj.weight"));
  assert(tensors.has("model.layers.0.self_attn.0.indexer.wk.weight") && !tensors.has("model.layers.0.self_attn.1.indexer.wk.weight"));
  assert.deepEqual(tensors.get("model.oe_embed_tokens15.weight"), [16476928, 512]);
  assert.equal(archOf(spec).kv(spec).cache[0].layers, 76);
});

test("Speech, router and projector modules outside the language model keep their checkpoint names", () => {
  const lfm = graphFor("LiquidAI/LFM3-Omni-2B").tensors;
  assert.deepEqual(lfm.get("model.audio_encoder.lfm.layers.0.feed_forward.w1.weight"), [1792, 768]);
  assert.deepEqual(lfm.get("model.depth_decoder.depth_embeddings.11.embedding.weight"), [2017, 1024]);
  assert.deepEqual(lfm.get("model.codebook_embedding.weight"), [24204, 2048]);
  const ocr = graphFor("baidu/Unlimited-OCR-2");
  assert.deepEqual(ocr.tensors.get("model.layers.0.self_attn.dash_router.head_cls"), [128]);
  assert.equal(termForLabel("DASH Router", ocr.spec)?.id, "dash");
  assert.deepEqual(graphFor("ibm-granite/granite-vision-5.0-4b").tensors.get("model.spatial_projectors.3.query"), [1, 16, 1152]);
});

test("Hybrid templates pick the right attention for each layer", () => {
  const ling = graphFor("inclusionAI/Ling-3.1-flash").spec;
  assert(ling.layerTypes.includes("linear_attention") && ling.layerTypes.at(-1) === "mla_attention");
  const ernie = graphFor("baidu/ERNIE-5.5-Flash-Base").spec;
  assert(ernie.layerTypes.includes("compressed_128") && ernie.layerTypes.includes("deepseek_sparse_attention"));
  assert.equal(termForLabel("Latent MoE", ernie)?.id, "multi-router");
  assert.equal(graphFor("moonshotai/Kimi-K3").tensors.get("language_model.model.embed_tokens.weight").length, 2);
});

test("Per-layer quantization skip lists match the same weights as a plain substring search", () => {
  const { config } = preset("perplexity-ai/hydra-1-flash"), q = quantInfo(config);
  assert(q.skip.length > 1000);
  const plain = name => q.skip.some(s => name.includes(s));
  const names = [...graphFor("perplexity-ai/hydra-1-flash").tensors.keys()].filter(n => !/experts\.\d*[1-9]\./.test(n));
  // quantizable 另外會排除 embedding、norm 等，所以只檢查名單造成的差別
  const open = { ...q, skip: [] };
  for (const n of names) assert.equal(quantizable(n, [2, 2], q), quantizable(n, [2, 2], open) && !plain(n), n);
});

test("Only draft models use the draft page", () => {
  assert.equal(graphFor("baidu/ERNIE-5.5-Flash-Preview").spec.draft, undefined);
  assert.equal(graphFor("baidu/ERNIE-5.5-Flash-Preview").spec.dspark > 0, true);
});
