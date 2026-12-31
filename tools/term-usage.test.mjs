import assert from "node:assert/strict";
import test from "node:test";
import { termUsage } from "../src/lib/termUsage.js";
import { loadModels } from "./models.mjs";

const { MODELS, VARIANTS } = loadModels(), usage = termUsage(MODELS, VARIANTS);
const ids = t => usage[t].groups.flatMap(([, l]) => l);

test("依技術找模型：條件嚴格的技術不會列出不相關的模型", () => {
  assert(ids("gqa").includes("Qwen/Qwen2.5-7B-Instruct"));
  for (const id of ["deepseek-ai/DeepSeek-V3", "openai-community/gpt2"]) assert(!ids("gqa").includes(id), id);
  assert(!ids("partial-rope").includes("bigscience/bloom"));
  assert(!ids("mtp").includes("google/gemma-4-31B-it"));
});

test("依技術找模型：自訂架構靠計算圖上的方塊列進來", () => {
  for (const [t, id] of [["mla", "baidu/ERNIE-5.5-Flash-Base"], ["attention-sink", "XiaomiMiMo/MiMo-V2.5"], ["mhc", "zai-org/GLM-5.3-Flash"],
    ["gdn", "allenai/olmicro-2.7b-base"], ["attnres", "thinkingmachines/Inkling-2-Mini"], ["latent-moe", "moonshotai/Kimi-K3"]]) assert(ids(t).includes(id), `${t} ${id}`);
});

test("依技術找模型：量化版只列在量化和格式的術語，草稿模型只列在 speculative decoding", () => {
  const quantized = new Set(Object.values(VARIANTS).flat());
  assert(!ids("gqa").some(id => quantized.has(id)));
  assert(ids("awq").some(id => quantized.has(id)));
  assert(!ids("sliding").some(id => /dflash|dspark/i.test(id)));
  for (const t of ["residual", "prefill-decode", "lora"]) assert(!usage[t], t);
  for (const [t, u] of Object.entries(usage)) assert.equal(new Set(ids(t)).size, u.n, t);
});
