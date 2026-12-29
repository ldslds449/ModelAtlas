#!/usr/bin/env node
/*
 * 在 Node 裡讀 models/*.json（網頁那邊用 import.meta.glob，見 src/lib/modelFiles.js）。
 *
 * 也可以直接執行，列出模型名稱（GitHub Actions 用來決定要 trace 哪些模型）：
 *   node tools/models.mjs                       全部
 *   node tools/models.mjs --trace               trace: true 的
 *   node tools/models.mjs --trace --changed-since <git ref>   只列這個 ref 之後有改到的檔案
 */
import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { buildModels } from "../src/lib/modelData.js";

export const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
export const MODELS_DIR = path.join(ROOT, "models");

function walk(dir) {
  if (!fs.existsSync(dir)) return [];
  return fs.readdirSync(dir, { withFileTypes: true }).flatMap(d => {
    const p = path.join(dir, d.name);
    return d.isDirectory() ? walk(p) : d.name.endsWith(".json") ? [p] : [];
  });
}

export function loadModels() {
  const files = {}, parseErrors = [];
  for (const f of walk(MODELS_DIR)) {
    const rel = path.relative(ROOT, f).split(path.sep).join("/");
    try { files[rel] = JSON.parse(fs.readFileSync(f, "utf8")); }
    catch (e) { parseErrors.push([rel, `JSON 格式錯誤：${e.message}`]); }
  }
  const data = buildModels(files);
  data.errors.unshift(...parseErrors);
  return data;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const args = process.argv.slice(2);
  const { MODELS, errors } = loadModels();
  for (const [f, e] of errors) console.error(`${f}：${e}`);
  let list = MODELS;
  if (args.includes("--trace")) list = list.filter(m => m.trace);
  const i = args.indexOf("--changed-since");
  if (i >= 0) {
    const out = execFileSync("git", ["diff", "--name-only", args[i + 1], "HEAD", "--", "models/"], { cwd: ROOT, encoding: "utf8" });
    const changed = new Set(out.split("\n").filter(Boolean).map(f => f.replace(/^models\//, "").replace(/\.json$/, "")));
    list = list.filter(m => changed.has(m.id));
  }
  console.log(list.map(m => m.id).join("\n"));
}
