import assert from "node:assert/strict";
import test from "node:test";
import { parseRef, weightForPath, weightSets } from "../src/lib/hf.js";
import { ggufSets, defaultGguf } from "../src/lib/gguf.js";

test("parseRef：名稱、子資料夾、網址", () => {
  assert.deepEqual(parseRef("Qwen/Qwen3-8B"), { id: "Qwen/Qwen3-8B", path: "" });
  assert.deepEqual(parseRef("  unsloth/X-GGUF/UD-Q4_K_XL/ "), { id: "unsloth/X-GGUF", path: "UD-Q4_K_XL" });
  assert.deepEqual(parseRef("https://huggingface.co/unsloth/X-GGUF/tree/main/Q8_0"), { id: "unsloth/X-GGUF", path: "Q8_0" });
  assert.deepEqual(parseRef("https://huggingface.co/unsloth/X-GGUF/tree/main"), { id: "unsloth/X-GGUF", path: "" });
  assert.deepEqual(parseRef("hf.co/a/b/blob/main/Q4_K_M/b-Q4_K_M-00001-of-00002.gguf?download=true"), { id: "a/b", path: "Q4_K_M/b-Q4_K_M-00001-of-00002.gguf" });
  assert.deepEqual(parseRef("https://huggingface.co/a/b/resolve/abc123/sub%20dir/x.gguf"), { id: "a/b", path: "sub dir/x.gguf" });
  assert.deepEqual(parseRef("qwen"), { id: "qwen", path: "" });
});

test("weightForPath：資料夾、GGUF 檔、分片、找不到", () => {
  const files = [
    "config.json", "model.safetensors",
    "fp8/config.json", "fp8/model.safetensors.index.json",
    "x-Q8_0.gguf",
    "Q4_K_M/x-Q4_K_M-00001-of-00002.gguf", "Q4_K_M/x-Q4_K_M-00002-of-00002.gguf",
    "UD/x-UD-Q2_K_XL.gguf", "UD/x-UD-Q4_K_M.gguf",
  ];
  const sets = [...weightSets(files).map(d => ({ key: d })), ...ggufSets(files).map(g => ({ key: g.key, files: g.files, quant: g.quant }))];
  const w = p => weightForPath(sets, p, defaultGguf);
  assert.equal(w("fp8"), "fp8");
  assert.equal(w("fp8/"), "fp8");
  assert.equal(w("fp8/config.json"), "fp8");
  assert.equal(w("x-Q8_0.gguf"), "x-Q8_0.gguf");
  assert.equal(w("Q4_K_M"), "Q4_K_M/x-Q4_K_M-00001-of-00002.gguf");
  assert.equal(w("Q4_K_M/x-Q4_K_M-00002-of-00002.gguf"), "Q4_K_M/x-Q4_K_M-00001-of-00002.gguf");
  assert.equal(w("UD"), "UD/x-UD-Q4_K_M.gguf", "資料夾裡有好幾個 GGUF 時照 defaultGguf 挑 Q4_K_M");
  assert.equal(w("nope"), null);
  assert.equal(w("nope/readme.md"), null);
  assert.equal(weightForPath([], "fp8", defaultGguf), null);
});
