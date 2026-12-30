/*
 * 多模態：視覺編碼器的註冊表。新增一種視覺編碼器 = 在 ENCODERS 加一個檔案：
 *   { id, match(vision_config, cfg), spec(vision_config, cfg, s, model_type) → v, build(s) → 圖片分支的節點陣列,
 *     audio?(s) → 聲音分支的節點陣列（有 v.audio 時）, output?(root, s) 改語言模型後面的輸出（例如語音） }
 * spec 回傳的 v 會放在 s.vis，build 可以從 s.vis 讀。
 */
import { op, par } from "../../lib/graph/ir.js";
import { withDefaults } from "../common.js";
import longcatVision from "./longcat.js";
import qwenVl from "./qwenvl.js";
import vit from "./vit.js";
import gemmaUnified from "./gemmaUnified.js";
import gemma4 from "./gemma4.js";
import llama4 from "./llama4.js";
import museMinimax from "./museMinimax.js";
import inkling from "./inkling.js";
import mllama from "./mllama.js";
import pixtral from "./pixtral.js";
import mimoVision from "./mimo.js";
import hybridVision from "./hybridVision.js";
import deepseek41Vision from "./deepseek41.js";
import hyv4Vision from "./hyv4.js";
import siglipProjectors from "./siglipProjectors.js";
import deepEncoder from "./deepEncoder.js";
import lfm3Vision from "./lfm3.js";
import perceptionEncoder from "./perceptionEncoder.js";
import molmo3Vision from "./molmo3.js";
import { LM_PREFIX, mistral3NewNames } from "./shared.js";

export const ENCODERS = [mllama, llama4, gemmaUnified, gemma4, pixtral, mimoVision, hybridVision, deepseek41Vision, hyv4Vision, museMinimax, inkling, siglipProjectors, deepEncoder, lfm3Vision, perceptionEncoder, molmo3Vision, longcatVision, qwenVl, vit];

export function withVision(s, cfg) {
  if (!cfg.vision_config) return s;
  const mt = String(cfg.model_type || "").toLowerCase();
  const vc = withDefaults({ model_type: mt, ...cfg.vision_config });
  s.lmPrefix = mistral3NewNames(cfg) ? "model.language_model." : LM_PREFIX[mt];
  const E = ENCODERS.find(e => e.match(vc, cfg));
  if (!E) { s.warnings.push(`看不懂這個模型的 vision_config（${vc.model_type || "沒有 model_type"}），圖只畫語言模型。`); return s; }
  const v = E.spec(vc, cfg, s, mt);
  v.encoder = E.id;
  v.kind ??= "custom";
  if (/^qwen4/.test(mt)) s.lmPrefix = "model.language_model.";
  s.vis = v;
  return s;
}
export const visionBranch = s => ENCODERS.find(e => e.id === s.vis.encoder).build(s);

/* 把語言模型的輸入改成「文字」「圖片」兩條分支，在 <image> token 的位置合併 */
export function addVision(root,s){
  const i = root.c.findIndex(n=>n.label==="Token Embedding");
  if (i<0) return root;
  const emb = root.c[i], x = emb.shape;
  if (s.vis.crossInput) {
    root.c.splice(0, i+1, par([{ label: "文字", c: root.c.slice(0, i+1) }, { label: "圖片", c: visionBranch(s) }]),
      op(s.vis.crossInput.label ?? "視覺特徵送往交叉注意力層", { kind: "sh", shape: x, sub: s.vis.crossInput.sub }));
    return root;
  }
  root.c[0].sub = "文字裡有 <image> 佔位 token";
  ENCODERS.find(e => e.id === s.vis.encoder).output?.(root, s);   // 語音輸出
  const ds = s.vis.deepstack && s.vis.deepstack.length;
  const audio = s.vis.audio && ENCODERS.find(e => e.id === s.vis.encoder).audio;
  root.c.splice(0, i+1,
    par([{label:"文字",c:root.c.slice(0,i+1)}, {label:"圖片",c:visionBranch(s)}, audio && {label:"聲音",c:audio(s)}]),
    op("合併",{kind:"ew",shape:x,sub:`用影像${audio ? "及音訊" : ""}特徵取代對應的佔位 token（masked_scatter）${ds?`；DeepStack 特徵另外加到前 ${ds} 層`:""}`}));
  return root;
}
