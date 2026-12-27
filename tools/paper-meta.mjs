/**
 * 向 arXiv 取得論文資料，產生 src/lib/papersMeta.js（標題、日期、第一作者、作者人數）。
 *
 *   node tools/paper-meta.mjs          只補還沒有的
 *   node tools/paper-meta.mjs --all    全部重新取得
 * 要抓哪些：papers.js 的 P("id", …)、N("id", …) 和 EXTRA，以及 glossary.js 裡引用的 arXiv 連結。
 */
import fs from "node:fs";
const at = f => new URL(`../src/lib/${f}`, import.meta.url);
const read = f => fs.readFileSync(at(f), "utf8");
const ids = new Set([...read("papers.js").matchAll(/\b[PN]\("(\d{4}\.\d{4,5})"/g)].map(m => m[1]));
for (const m of (read("papers.js").match(/const EXTRA = \{[\s\S]*?\};/) || [""])[0].matchAll(/\d{4}\.\d{4,5}/g)) ids.add(m[0]);
for (const m of read("glossary.js").matchAll(/arxiv\.org\/(?:abs|pdf|html)\/(\d{4}\.\d{4,5})/g)) ids.add(m[1]);
const keep = o => Object.fromEntries(Object.entries(o).filter(([id]) => ids.has(id)));
const meta = fs.existsSync(at("papersMeta.js")) && !process.argv.includes("--all") ? keep((await import(at("papersMeta.js"))).META) : {};
const need = [...ids].filter(id => !meta[id]);
const clean = s => s.replace(/\s+/g, " ").trim().replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&amp;/g, "&");
const text = (s, tag) => clean((s.match(new RegExp(`<${tag}>([\\s\\S]*?)</${tag}>`)) || [])[1] || "");
for (let i = 0; i < need.length; i += 60) {
  if (i) await new Promise(r => setTimeout(r, 3000));   // arXiv 要求的間隔
  const res = await fetch(`https://export.arxiv.org/api/query?max_results=60&id_list=${need.slice(i, i + 60).join(",")}`);
  if (!res.ok) throw new Error(`arXiv 回應 ${res.status}`);
  for (const [, e] of (await res.text()).matchAll(/<entry>([\s\S]*?)<\/entry>/g)) {
    const id = (text(e, "id").match(/(\d{4}\.\d{4,5})/) || [])[1];
    if (!id) continue;
    const authors = [...e.matchAll(/<name>([\s\S]*?)<\/name>/g)].map(m => clean(m[1]));
    meta[id] = { title: text(e, "title"), date: text(e, "published").slice(0, 10), author: authors[0], authors: authors.length };
  }
}
fs.writeFileSync(at("papersMeta.js"), `/* 由 tools/paper-meta.mjs 產生，不要手改 */\nexport const META = {\n${Object.keys(meta).sort().map(id => `  "${id}": ${JSON.stringify(meta[id])},`).join("\n")}\n};\n`);
const miss = [...ids].filter(id => !meta[id]);
console.log(`共 ${Object.keys(meta).length} 篇，新取得 ${need.length - miss.length} 篇${miss.length ? `，找不到：${miss.join(", ")}` : ""}`);
