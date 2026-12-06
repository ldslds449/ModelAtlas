/*
 * 多模態：視覺編碼器的註冊表。新增一種視覺編碼器 = 在 ENCODERS 加一個檔案：
 *   { id, match(vision_config, cfg), spec(vision_config, cfg, s, model_type) → v, build(s) → 圖片分支的節點陣列 }
 * spec 回傳的 v 會放在 s.vis，build 可以從 s.vis 讀。
 */
import { op, par, renamePaths } from "../../lib/graph/ir.js";
import { withDefaults } from "../common.js";
import qwenVl from "./qwenvl.js";
import vit from "./vit.js";

export const ENCODERS = [qwenVl, vit];

export function withVision(s, cfg) {
  if (!cfg.vision_config) return s;
  const mt = String(cfg.model_type || "").toLowerCase(), vc = withDefaults(cfg.vision_config);
  const E = ENCODERS.find(e => e.match(vc, cfg));
  if (!E) { s.warnings.push(`看不懂這個模型的 vision_config（${vc.model_type || "沒有 model_type"}），圖只畫語言模型。`); return s; }
  const v = E.spec(vc, cfg, s, mt);
  v.encoder = E.id;
  if (/^qwen4/.test(mt)) s.lmPrefix = "model.language_model.";
  s.vis = v;
  return s;
}
export const visionBranch = s => ENCODERS.find(e => e.id === s.vis.encoder).build(s);

/* 把語言模型的輸入改成「文字」「圖片」兩條分支，在 <image> token 的位置合併 */
export function addVision(root,s){
  if (s.lmPrefix) renamePaths(root, p => p.startsWith("model.") ? s.lmPrefix+p.slice(6) : p==="lm_head.weight" && /^language_model\./.test(s.lmPrefix) ? "language_model.lm_head.weight" : p);
  const i = root.c.findIndex(n=>n.label==="Token Embedding");
  if (i<0) return root;
  const emb = root.c[i], x = emb.shape;
  root.c[0].sub = "文字裡有 <image> 佔位 token";
  const ds = s.vis.deepstack && s.vis.deepstack.length;
  root.c.splice(0, i+1,
    par([{label:"文字",c:root.c.slice(0,i+1)}, {label:"圖片",c:visionBranch(s)}]),
    op("合併",{kind:"ew",shape:x,sub:`<image> token 的位置換成影像 token（masked_scatter）${ds?`；DeepStack 特徵另外加到前 ${ds} 層`:""}`}));
  return root;
}
