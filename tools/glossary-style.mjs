/**
 * 術語說明的用詞表和用詞檢查（npm run check 會用到）。
 *
 * 寫術語（src/lib/glossary.js、glossaryIntro.js、tradeoffs.js）時照這份用詞：
 *   KEEP_EN  保留英文、不要翻譯的詞（翻了反而對不上論文、程式碼和圖上的方塊名稱）
 *   ZH       一律用中文的詞
 *   PREFER   大陸用語 / 不自然的說法 → 這個專案用的說法。出現左邊的詞，npm run check 會失敗
 *   SIMPLIFIED 常見的簡體字。出現就失敗（通常是複製來的文字沒轉繁體）
 * 另外檢查 plain（為什麼需要它）的長度和開頭，那是警告、不會失敗。
 *
 * 要加詞：直接改下面的表。有的詞兩岸都用、但意思不同（例如「文件」「項目」「循環」），
 * 不要放進 PREFER，否則會誤判。
 * 「推理」在這裡保留給 reasoning（推理模型），inference 寫「推論」；「激活」「張量」台灣也常用，不禁止。
 */

export const KEEP_EN = [
  "token", "head", "attention", "query / key / value（Q、K、V）", "hidden（hidden 向量、hidden size）", "embedding", "logits", "softmax",
  "KV cache", "context", "prompt", "decode / prefill", "layer norm / RMSNorm", "residual", "MLP / FFN", "expert / router（MoE）",
  "gate", "patch", "checkpoint", "tensor（方塊、權重的名稱）", "batch", "kernel", "scale",
  "模型、方法、論文名稱（GQA、RoPE、Gated DeltaNet、Qwen3…）",
];

export const ZH = [
  "向量、矩陣、維度、參數、權重", "訓練、推論（inference；「推理」留給 reasoning）、微調", "記憶體（不是內存 / 顯存）", "序列、位置", "量化、精度",
  "正規化（動詞也可以寫 normalize）", "取樣", "平行", "資料（不是數據）", "影像、圖片（不是視頻、圖像）",
];

export const PREFER = {
  "信息": "資訊", "數據": "資料", "默認": "預設", "內存": "記憶體", "顯存": "GPU 記憶體（VRAM）", "緩存": "快取（或 cache）",
  "軟件": "軟體", "硬件": "硬體", "網絡": "網路", "模塊": "模組", "支持": "支援", "調用": "呼叫", "運行": "執行",
  "文本": "文字", "視頻": "影片", "算子": "運算子", "歸一化": "正規化 / normalize", "魯棒": "穩健",
  "采樣": "取樣", "採樣": "取樣", "設置": "設定", "獲取": "取得", "字符": "字元", "遍歷": "走訪", "線程": "執行緒", "進程": "行程",
  "帶寬": "頻寬", "質量": "品質", "交互": "互動", "用戶": "使用者", "鏈接": "連結", "屏幕": "螢幕", "詞嵌入": "embedding", "注意力頭": "attention head",
};

export const SIMPLIFIED = "这个们说时为与发实现数据码计头层维录输图网络应该过动态经页长门问间关观点进开东车给两从对种样无还没让认识记读写变权归类项万语义学习练确试错误闭标签产单复杂简带书见规视觉风";

// 純文字（去掉 LaTeX）裡的用詞問題
export function lintText(text) {
  const t = String(text).replace(/\$\$[\s\S]*?\$\$|\$[^$]*\$/g, " ");
  const out = [];
  for (const [bad, good] of Object.entries(PREFER)) if (t.includes(bad)) out.push(`「${bad}」→「${good}」`);
  const simp = [...new Set([...t].filter(c => SIMPLIFIED.includes(c)))];
  if (simp.length) out.push(`簡體字：${simp.join("")}`);
  return out;
}

// 術語裡所有給人看的文字（不含 id、比對用的 aliases、函式）
export function termTexts(t) {
  const out = [];
  const walk = (v, where) => {
    if (typeof v === "string") out.push([where, v]);
    else if (Array.isArray(v)) v.forEach((x, i) => walk(x, `${where}[${i}]`));
    else if (v && typeof v === "object") for (const [k, x] of Object.entries(v)) walk(x, `${where}.${k}`);
  };
  for (const k of ["name", "summary", "plain", "what", "formula", "traits", "notes", "uses", "tradeoff"]) if (t[k] != null) walk(t[k], k);
  return out;
}

// plain 的寫法提醒（警告）
export function plainWarnings(t) {
  const p = t.plain || "", w = [];
  const n = [...p.replace(/\$[^$]*\$/g, "x")].length;
  if (n < 60) w.push(`plain 只有 ${n} 字，可能沒講清楚問題和比喻`);
  if (n > 260) w.push(`plain 有 ${n} 字，太長了，細節移到 what / notes`);
  if (/^\s*\$/.test(p)) w.push("plain 一開頭就是公式，先講問題");
  return w;
}
