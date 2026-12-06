// 匯入官方 safetensors 系列；GGUF / MLX 與音訊、embedding、reward 模型不屬於此檢視器的架構。
import fs from "node:fs";
import { modelErrors } from "../src/lib/modelData.js";

const response = await fetch("https://huggingface.co/api/models?author=Qwen&search=Qwen&limit=1000");
if (!response.ok) throw new Error(`模型清單：HTTP ${response.status}`);
const models = (await response.json()).filter(m => /^Qwen\/Qwen(3\.[568]|3|2\.5|2)-/.test(m.id)
  && !/(GGUF|MLX|Embedding|Reranker|ASR|TTS|Omni|Audio|ForcedAligner|SafeRL|RM-|PRM)/i.test(m.id));
const failures = [];
for (let i = 0; i < models.length; i += 5) {
  await Promise.all(models.slice(i, i + 5).map(async ({ id }) => {
    try {
      const r = await fetch(`https://huggingface.co/${id}/resolve/main/config.json`);
      if (!r.ok) throw new Error(`config：HTTP ${r.status}`);
      const config = await r.json(), revision = r.headers.get("x-repo-commit");
      if (!revision) throw new Error("缺少 config commit");
      const file = `models/${id}.json`;
      const old = fs.existsSync(file) ? JSON.parse(fs.readFileSync(file, "utf8")) : {};
      const family = "qwen" + id.match(/Qwen\/Qwen(3\.[568]|3|2\.5|2)-/)[1];
      const m = { id, family,
        ...(old.order == null ? {} : { order: old.order }), trace: true, revision,
        sources: [`https://huggingface.co/${id}/blob/${revision}/config.json`],
        ...(old.expect ? { expect: old.expect } : {}), config };
      const errors = modelErrors(m, file);
      if (errors.length) throw new Error(errors.join("；"));
      fs.writeFileSync(file, JSON.stringify(m, null, 2) + "\n");
    } catch (e) { failures.push(`${id}: ${e.message}`); }
  }));
  console.log(`${Math.min(i + 5, models.length)}/${models.length}`);
}
if (failures.length) throw new Error(failures.join("\n"));
