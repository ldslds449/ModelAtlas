/*
 * 內建模型資料：models/<org>/<name>.json，一個模型一個檔案。
 *   {
 *     id        Hugging Face 名稱，必須和檔案路徑一致（models/Qwen/Qwen3-0.6B.json → "Qwen/Qwen3-0.6B"）
 *     family    模型系列：見下面 FAMILIES
 *     order     同一系列裡的排序（小的在前；選填）
 *     modalities 支援的輸入，例如 ["text","image","video","audio"]（選填；沒寫時從 config 判斷，見 modalities()）
 *     trace     GitHub Actions 要不要跑實際 trace（public/graphs）
 *     note      config 裡有推測的數值時，說明哪些是推測的（選填；頁面上會顯示）
 *     revision  config 快照取自的 Hugging Face commit（40 字元 sha；選填）。有寫時 trace 也固定讀這個 commit
 *     weightDir config 和權重放在 repo 的哪個子資料夾（選填；一個 repo 放好幾個模型時用，例如 LLaDA3.0-Live 的 thinker）
 *     sources   數值的來源（網址或文件名稱）
 *     expect    {params, from}：預期的參數量，npm run check 會比對；from = trace | header | official | template
 *     config    config.json 的快照（只保留畫圖需要的欄位 + torch_dtype + quantization_config）
 *   }
 * 網頁用 import.meta.glob 讀（src/lib/modelFiles.js），Node 工具用 tools/models.mjs 讀，兩邊都經過 buildModels。
 */
export const FAMILIES = [
  { id: "qwen2", title: "Qwen2" },
  { id: "qwen2.5", title: "Qwen2.5" },
  { id: "qwen3", title: "Qwen3" },
  { id: "qwen3.5", title: "Qwen3.5" },
  { id: "qwen3.6", title: "Qwen3.6" },
  { id: "qwen3.8", title: "Qwen3.8" },
  { id: "qwen4", title: "Qwen4（實驗）" },
  { id: "llama", title: "Llama" },
  { id: "mistral", title: "Mistral / Mixtral" },
  { id: "gemma", title: "Gemma" },
  { id: "inkling", title: "Inkling" },
  { id: "lfm", title: "Liquid Foundation Models" },
  { id: "deepseek", title: "DeepSeek" },
  { id: "minimax", title: "MiniMax" },
  { id: "ornith", title: "Ornith" },
  { id: "glm", title: "GLM" },
  { id: "kimi", title: "Kimi" },
  { id: "hunyuan", title: "Hunyuan" },
  { id: "gpt-oss", title: "gpt-oss" },
  { id: "nemotron", title: "Nemotron" },
  { id: "muse", title: "Muse Glimmer" },
  { id: "smollm", title: "SmolLM" },
  { id: "phi", title: "Phi" },
  { id: "olmo", title: "Olmo" },
  { id: "llava", title: "LLaVA" },
  { id: "gpt2", title: "GPT-2" },
  { id: "bert", title: "BERT" },
  { id: "t5", title: "T5 / FLAN-T5" },
  { id: "bloom", title: "BLOOM" },
  { id: "falcon", title: "Falcon" },
  { id: "gpt-neox", title: "GPT-NeoX" },
  { id: "opt", title: "OPT" },
  { id: "roberta", title: "RoBERTa" },
  { id: "starcoder", title: "StarCoder" },
  { id: "step", title: "StepFun" },
  { id: "mimo", title: "MiMo" },
  { id: "ling", title: "Ling" },
  { id: "longcat", title: "LongCat" },
  { id: "baidu", title: "百度 ERNIE / OCR" },
  { id: "minicpm", title: "MiniCPM" },
  { id: "intern", title: "Intern" },
  { id: "youtu", title: "Youtu" },
  { id: "exaone", title: "EXAONE" },
  { id: "granite", title: "Granite" },
  { id: "molmo", title: "Molmo" },
  { id: "clef", title: "Cloudflare Clef" },
  { id: "vllm-sr", title: "vLLM Semantic Router" },
  { id: "ergo", title: "Amazon Ergo" },
  { id: "agnes", title: "Agnes" },
  { id: "arcee", title: "Arcee" },
  { id: "video-gen", title: "影片生成" },
  { id: "other", title: "其他" },
  { id: "draft", title: "草稿模型" },
];
const FAMILY_IDS = new Set(FAMILIES.map(g => g.id));
const FAMILY_TITLES = Object.fromEntries(FAMILIES.map(g => [g.id, g.title]));

const SERIES = {
  llama: /^((?:Meta-)?Llama-\d+(?:\.\d+)?)/i,
  mistral: /^(Mistral-(?:Large|Small|Nemo)|Mistral|Mixtral|Ministral|NemoChonk)(?=-)/i,
  gemma: /^(gemma-\d+)/i,
  deepseek: /^(DeepSeek-(?:LLM|OCR|V\d+(?:\.\d+)?|R\d+))/i,
  lfm: /^(LFM\d+(?:\.\d+)?)/i,
  minimax: /^(MiniMax-M\d+)/i,
  glm: /^(GLM-\d+)/i,
  inkling: /^(Inkling(?:-\d+)?)/i,
  ling: /^(Ling-\d+\.\d+)/i,
  baidu: /^(ERNIE-\d+\.\d+|Unlimited|PaddleOCR-VL)/i,
  minicpm: /^(MiniCPM(?:-V|-o|\d+))/i,
  intern: /^(Intern|Sage)(?=-)/i,
  granite: /^(granite-(?:docling|vision))/i,
  clef: /^(clairic)/i,
  muse: /^(Muse-Glimmer(?:-\d+\.\d+)?)(?=-)/i,
  nemotron: /(Nemotron(?:-\d+(?:\.\d+)?)?)/i,
};

export function pickerFamily(family) {
  if (family.startsWith("qwen")) return { id: "qwen", title: "Qwen" };
  return { id: family, title: FAMILY_TITLES[family] };
}

export function pickerGroup(model) {
  const { family, id } = model;
  const name = id.slice(id.indexOf("/") + 1);
  if (family.startsWith("qwen")) {
    const branch = name.match(/-(VL|Coder|Math|Next)(?=-|$)/i)?.[1];
    return FAMILY_TITLES[family] + (branch ? " " + branch : "");
  }
  const series = SERIES[family]?.exec(name)?.[1];
  return series?.replace(/^Meta-/i, "").replace(/^gemma/i, "Gemma").replace(/^deepseek-llm/i, "DeepSeek-LLM").replace(/^granite-(.)/i, (_, a) => "Granite " + a.toUpperCase()).replace(/^clairic/, "Clairic") ?? FAMILY_TITLES[family];
}

export const MODALITY = { text: "文字", image: "圖片", video: "影片", audio: "聲音" };

/** 模型支援的輸入：模型檔有寫 modalities 就用它，否則從 config 判斷（vision_config → 圖片，video token → 影片，audio_config → 聲音） */
export function modalities(m) {
  if (m.modalities) return m.modalities;
  const c = m.config || {}, out = ["text"];
  if (c.vision_config) out.push("image");
  if (c.video_token_id != null || c.video_token_index != null) out.push("video");
  if (c.audio_config || (c.audio_config !== null && (c.audio_token_id != null || c.audio_token_index != null))) out.push("audio");
  return out;
}

/* 官方量化版的名稱後綴，依顯示順序（bits 多的在前） */
const QUANT_ORDER = ["FP8", "GPTQ-Int8", "AWQ", "GPTQ-Int4", "NVFP4", "INT4"];
const QUANT_RE = new RegExp(`-(${QUANT_ORDER.join("|")})$`);
/** 量化版名稱的後綴（"Qwen/Qwen2-7B-Instruct-AWQ" → "AWQ"），不是量化版時是 null */
export const quantSuffix = id => id.match(QUANT_RE)?.[1] ?? null;
/** 量化版對應的原始模型名稱（只看名稱） */
export const quantBase = id => quantSuffix(id) ? id.replace(QUANT_RE, "") : null;

/** 檢查一個模型檔；回傳錯誤訊息陣列（空的代表沒問題） */
export function modelErrors(m, file) {
  const e = [];
  const want = file && file.replace(/\\/g, "/").replace(/^.*?models\//, "").replace(/\.json$/, "");
  if (!m || typeof m !== "object") return ["不是 JSON 物件"];
  if (!m.id) e.push("沒有 id");
  else if (want && m.id !== want) e.push(`id「${m.id}」和檔案路徑「${want}」不一致`);
  if (!FAMILY_IDS.has(m.family)) e.push(`family 要是 ${[...FAMILY_IDS].join(" / ")}（新系列先加到 FAMILIES），現在是「${m.family}」`);
  if (m.modalities != null && !(Array.isArray(m.modalities) && m.modalities.every(x => x in MODALITY))) e.push(`modalities 要是 ${Object.keys(MODALITY).join(" / ")} 的陣列`);
  if (!m.config || typeof m.config !== "object") e.push("沒有 config");
  else if (!m.config.model_type && !m.config.speculators_config) e.push("config 沒有 model_type");   // speculators 格式的草稿模型只有 architectures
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
 *   INFO     {id: 模型資料（含 note、sources、expect）；官方量化版會多一個 base = 原始模型的 id}
 *   VARIANTS {原始模型 id: [官方量化版 id…]}（同一個模型的 AWQ / GPTQ / FP8 等另外的 Hugging Face repo）
 *   errors   [[檔案, 訊息]]（網頁會略過有錯的檔案，npm run check 會報錯）
 */
export function buildModels(files) {
  const MODELS = [], errors = [];
  for (const [file, m] of Object.entries(files)) {
    const e = modelErrors(m, file);
    if (e.length) { errors.push(...e.map(x => [file, x])); continue; }
    MODELS.push(m);
  }
  const gi = Object.fromEntries(FAMILIES.map((g, i) => [g.id, i]));
  MODELS.sort((a, b) => gi[a.family] - gi[b.family] || (a.order ?? 1e9) - (b.order ?? 1e9) || a.id.localeCompare(b.id));
  const PRESETS = Object.fromEntries(MODELS.map(m => [m.id, m.config]));
  const INFO = Object.fromEntries(MODELS.map(m => [m.id, m]));
  // 官方量化版：名稱是「原始模型名稱-量化方式」、config 有 quantization_config，且原始模型也在內建資料裡
  const VARIANTS = {};
  for (const m of MODELS) {
    const b = quantBase(m.id);
    if (!b || !m.config.quantization_config || !INFO[b] || INFO[b].config.quantization_config) continue;
    INFO[m.id] = { ...m, base: b };
    (VARIANTS[b] ||= []).push(m.id);
  }
  const rank = id => QUANT_ORDER.indexOf(quantSuffix(id));
  for (const l of Object.values(VARIANTS)) l.sort((a, b) => rank(a) - rank(b));
  return { MODELS, PRESETS, INFO, VARIANTS, errors };
}
