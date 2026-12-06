/*
 * 內建模型資料：models/<org>/<name>.json，一個模型一個檔案。
 *   {
 *     id        Hugging Face 名稱，必須和檔案路徑一致（models/Qwen/Qwen3-0.6B.json → "Qwen/Qwen3-0.6B"）
 *     group     選單分組：text | multimodal | quantized | qwen4
 *     order     同一組裡的排序（小的在前；選填）
 *     trace     GitHub Actions 要不要跑實際 trace（public/graphs）
 *     note      config 裡有推測的數值時，說明哪些是推測的（選填；頁面上會顯示）
 *     revision  config 快照取自的 Hugging Face commit（40 字元 sha；選填）。有寫時 trace 也固定讀這個 commit
 *     sources   數值的來源（網址或文件名稱）
 *     expect    {params, from}：預期的參數量，npm run check 會比對；from = trace | header | official | template
 *     config    config.json 的快照（只保留畫圖需要的欄位 + torch_dtype + quantization_config）
 *   }
 * 網頁用 import.meta.glob 讀（src/lib/presets.js），Node 工具用 tools/models.mjs 讀，兩邊都經過 buildModels。
 */
export const GROUPS = [
  { id: "text", title: "語言模型" },
  { id: "multimodal", title: "多模態" },
  { id: "quantized", title: "量化" },
  { id: "qwen4", title: "Qwen4 系列" },
];
const GROUP_IDS = new Set(GROUPS.map(g => g.id));

/** 檢查一個模型檔；回傳錯誤訊息陣列（空的代表沒問題） */
export function modelErrors(m, file) {
  const e = [];
  const want = file && file.replace(/\\/g, "/").replace(/^.*?models\//, "").replace(/\.json$/, "");
  if (!m || typeof m !== "object") return ["不是 JSON 物件"];
  if (!m.id) e.push("沒有 id");
  else if (want && m.id !== want) e.push(`id「${m.id}」和檔案路徑「${want}」不一致`);
  if (!GROUP_IDS.has(m.group)) e.push(`group 要是 ${[...GROUP_IDS].join(" / ")}，現在是「${m.group}」`);
  if (!m.config || typeof m.config !== "object") e.push("沒有 config");
  else if (!m.config.model_type) e.push("config 沒有 model_type");
  if (m.trace != null && typeof m.trace !== "boolean") e.push("trace 要是 true / false");
  if (m.expect && !(Number.isInteger(m.expect.params) && m.expect.params > 0)) e.push("expect.params 要是正整數");
  if (m.sources && !Array.isArray(m.sources)) e.push("sources 要是陣列");
  if (m.revision != null && !/^[0-9a-f]{40}$/.test(m.revision)) e.push("revision 要是 40 字元的 commit sha");
  return e;
}

/**
 * files：{路徑: 內容}。回傳
 *   MODELS   排好順序的模型清單
 *   PRESETS  {id: config}
 *   INFO     {id: 模型資料（含 note、sources、expect）}
 *   errors   [[檔案, 訊息]]（網頁會略過有錯的檔案，npm run check 會報錯）
 */
export function buildModels(files) {
  const MODELS = [], errors = [];
  for (const [file, m] of Object.entries(files)) {
    const e = modelErrors(m, file);
    if (e.length) { errors.push(...e.map(x => [file, x])); continue; }
    MODELS.push(m);
  }
  const gi = Object.fromEntries(GROUPS.map((g, i) => [g.id, i]));
  MODELS.sort((a, b) => gi[a.group] - gi[b.group] || (a.order ?? 1e9) - (b.order ?? 1e9) || a.id.localeCompare(b.id));
  const PRESETS = Object.fromEntries(MODELS.map(m => [m.id, m.config]));
  const INFO = Object.fromEntries(MODELS.map(m => [m.id, m]));
  return { MODELS, PRESETS, INFO, errors };
}
