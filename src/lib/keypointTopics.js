/*
 * 重點整理的主題和子分類。架構檔的 keyPoints 用 k(子分類, 文字) 標每一點；
 * 側欄依這裡的順序分組顯示，沒有點的子分類不顯示。沒標子分類的字串歸到「其他」。
 */
export const TOPICS = [
  { id: "infer", title: "推論", subs: [
    ["cost", "計算量與速度"], ["mem", "記憶體"], ["ctx", "位置與長度"], ["arch", "結構特色"], ["vis", "視覺"], ["use", "用法"], ["other", "其他"]] },
  { id: "train", title: "訓練", subs: [
    ["mem", "記憶體"], ["tune", "微調"], ["obj", "目標與優化器"], ["stable", "穩定性"], ["arch", "結構細節"], ["other", "其他"]] },
];
export const k = (sub, text) => ({ sub, text });
