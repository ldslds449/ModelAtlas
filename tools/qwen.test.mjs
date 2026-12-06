import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { toSpec, buildGraph, expectedTensors, archOf } from "../src/lib/model.js";
import { logicalize } from "../src/lib/quant.js";
import { detailSections } from "../src/lib/summary.js";
import { TERMS } from "../src/lib/glossary.js";

const spec = name => toSpec(JSON.parse(fs.readFileSync(new URL(`../models/Qwen/${name}.json`, import.meta.url))).config);

test("Qwen hybrid：GDN、attention、MoE 與 checkpoint 格式", () => {
  const dense = spec("Qwen3.5-0.8B"), next = spec("Qwen3-Coder-Next"), moe = spec("Qwen3.5-35B-A3B");
  assert.equal(dense.family, "qwen-hybrid");
  assert.equal(dense.rotaryDim, 64);
  const kv = archOf(dense).kv(dense);
  assert.equal(kv.La, 6);
  assert.equal(kv.Lg, 18);
  assert.equal(kv.perTok, 12288);
  assert.equal(kv.stateTotal, 18 * (16 * 128 * 128 * 4 + 6144 * 4 * 2));
  const tensors = s => new Map(expectedTensors(buildGraph(s)).map(t => [t.name, t.shape]));
  assert.deepEqual(tensors(next).get("model.layers.0.linear_attn.in_proj_qkvz.weight"), [12288, 2048]);
  assert.deepEqual(tensors(next).get("model.layers.0.mlp.experts.0.gate_proj.weight"), [512, 2048]);
  assert.deepEqual(tensors(moe).get("model.language_model.layers.0.mlp.experts.gate_up_proj"), [256, 1024, 2048]);
  for (const s of [dense, next, moe]) {
    assert(!JSON.stringify(detailSections(s)).includes("learned absolute"));
    for (const id of ["gdn", "gated-attn", "partial-rope", "kvcache", "glu"]) assert(TERMS.find(t => t.id === id).applies(s), id);
    assert(!TERMS.find(t => t.id === "gr").applies(s));
  }
});

test("tied checkpoint：共用權重參數只算一次，保留實際 bytes", () => {
  const emb = { name: "model.embed_tokens.weight", shape: [4, 2], dtype: "BF16" };
  const head = { ...emb, name: "lm_head.weight" }, expected = new Map([[emb.name, emb.shape]]);
  const tied = logicalize([emb, head], null, expected, true);
  assert.equal(tied.length, 1);
  assert.equal(tied[0].bytes, 32);
  assert.equal(tied[0].stored.length, 2);
  assert.equal(logicalize([emb, head], null, expected, false).length, 2);
  assert.equal(logicalize([emb, { ...head, shape: [5, 2] }], null, expected, true).length, 2);
});
