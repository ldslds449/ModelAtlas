/*
 * 架構註冊表。新增架構 = 新增一個檔案並加到 ARCHS（順序 = 比對順序，decoder 是最後的通用模板）。
 * 架構檔的格式：
 *   {
 *     id, name,
 *     modelTypes: ["..."] 或 match(model_type, mergedConfig, rawConfig) → bool,
 *     spec(c, cfg, {mt, arch, warnings}) → s     c 是合併過 text_config 的 config
 *     build(s) → 圖（src/lib/graph/ir.js 的節點）
 *     kv?(s) → {perTok, full, ...}               KV cache（bf16、每 token 的 bytes）
 *     keyPoints?(s, {kv, graph, total, active, moe}) → {infer: [], train: []}   重點整理（推論 / 訓練），每點用 k(子分類, 文字)，子分類見 lib/keypointTopics.js
 *     runs?(s, 權重名稱) → 每產生 1 個 token 這個權重用幾次（預設 1；有 s.loop 時核心層是輪數），用在計算量
 *     audio?(s) → 聲音分支的節點（只有聲音、沒有圖片的模型，s.audio 是編碼器的設定）
 *     share?(s, 權重名稱) → 一個 token 用到這個權重的幾分之幾（預設 1；例如每種模態各一份的權重是 1/3），用在每 token 啟用的參數
 *     terms?                                      適用的術語 id；不是語言模型時用，有寫就只算這些
 *     layers?(s) → 每層類型條（預設由 src/lib/layers.js 從 s.layerTypes / s.ffnTypes 產生）
 *     sections?(s, helpers) → [[標題, [[k, v], ...]], ...]   架構細節（不給就用通用的）
 *   }
 * 詳細步驟見 .claude/skills/add-model-architecture/SKILL.md
 */
import { mergeText } from "./common.js";
import { configDtype } from "../lib/tensors.js";
import { addAudio } from "./audio.js";
import { withVision, addVision } from "./vision/index.js";
import qwen4 from "./qwen4.js";
import qwenHybrid from "./qwenHybrid.js";
import gpt2 from "./gpt2.js";
import bert from "./bert.js";
import decoder from "./decoder.js";
import lfm from "./lfm.js";
import nemotron from "./nemotron.js";
import deepseek4 from "./deepseek4.js";
import hyv4 from "./hyv4.js";
import gemma4 from "./gemma4.js";
import t5 from "./t5.js";
import classicDecoder from "./classicDecoder.js";
import step from "./step.js";
import mimo from "./mimo.js";
import kdaHybrid from "./kdaHybrid.js";
import ling from "./ling.js";
import youtu from "./youtu.js";
import ernie55 from "./ernie55.js";
import longcat from "./longcat.js";
import minimax from "./minimax.js";
import inkling from "./inkling.js";
import ergo from "./ergo.js";
import nemochonk from "./nemochonk.js";
import olmicro from "./olmicro.js";
import afmoe from "./afmoe.js";
import zaya from "./zaya.js";
import glmLoop from "./glmLoop.js";
import river1 from "./river1.js";
import dory2 from "./dory2.js";
import sageNcp from "./sageNcp.js";
import magi2 from "./magi2.js";
import renamedDecoder from "./renamedDecoder.js";
import draft from "./draft.js";
import draftReference from "./draftReference.js";
import { mistralWeights } from "./mistralWeights.js";
import { grp, op, par, renamePaths } from "../lib/graph/ir.js";
import { jointSchemaHead, lin, normGrp } from "../lib/graph/blocks.js";

export const ARCHS = [draft, magi2, qwen4, qwenHybrid, gpt2, bert, lfm, nemotron, deepseek4, hyv4, gemma4, t5, classicDecoder, step, mimo, kdaHybrid, ling, youtu, ernie55, longcat, minimax, inkling, ergo, draftReference, nemochonk, olmicro, zaya, glmLoop, afmoe, river1, dory2, sageNcp, renamedDecoder, decoder];
export const archOf = s => ARCHS.find(a => a.id === s.family) || decoder;

/** 量化方法的簡稱（術語「這個模型用到」用）：gptq、awq、nf4、fp4、int8（bitsandbytes）、fp8、mxfp4、compressed-tensors…；沒有量化是 null */
function quantKind(qc) {
  if (!qc) return null;
  const m = String(qc.quant_method || qc.quant_type || "").toLowerCase();
  if (m === "bitsandbytes" || m === "bnb" || qc.load_in_4bit || qc.load_in_8bit) return qc.load_in_4bit || qc._load_in_4bit ? String(qc.bnb_4bit_quant_type || "nf4").toLowerCase() : "int8";
  return m || null;
}
/** Qwen3-Omni：只畫 thinker（文字 + 視覺 + 音訊），talker 和 code2wav（語音輸出）不畫 */
function flattenThinker(cfg) {
  if (!cfg.thinker_config) return cfg;
  const { thinker_config: t, talker_config, code2wav_config, ...top } = cfg;
  return { ...t, ...top, model_type: cfg.model_type, unused: talker_config || code2wav_config || cfg.enable_audio_output ? ["talker.", "code2wav."] : null };
}
/** Mistral 的 params.json（NemoChonk）：vision_encoder → vision_config，讓 Pixtral 編碼器可以讀 */
function fromMistralParams(cfg) {
  const v = cfg.vision_encoder;
  if (!v || cfg.vision_config) return cfg;
  return { ...cfg, spatial_merge_size: v.spatial_merge_size, multimodal_projector_bias: v.adapter_bias ?? false,
    projector_hidden_act: v.projector_gelu_tanh_approximate ? "gelu_pytorch_tanh" : "gelu",
    vision_config: { model_type: "pixtral", hidden_size: v.hidden_size, intermediate_size: v.intermediate_size, num_attention_heads: v.num_attention_heads,
      head_dim: v.hidden_size / v.num_attention_heads, num_hidden_layers: v.num_hidden_layers, patch_size: v.patch_size, num_channels: v.num_channels,
      image_size: v.image_size, rope_theta: v.rope_theta, hidden_act: "silu" } };
}
/** SenseNova-Decision：主幹是整份 Qwen3.5 config（backbone_config），LM Head 換成 num_classes 列；框和時間的 head 寬度在 sensenova_decision/config.json（模型檔放進 decision_config.head） */
function fromBackbone(cfg) {
  if (cfg.model_type !== "sensenova_decision") return cfg;
  const { backbone_config, ...top } = cfg, d = cfg.decision_config || {}, h = d.head || {};
  return { ...top, ...backbone_config, tie_word_embeddings: false, text_config: { ...backbone_config.text_config, tie_word_embeddings: false },
    decision_config: { ...d, codes: { length: cfg.num_classes ?? 255 }, attention_mode: "noncausal_full_attention" },
    outer: { type: cfg.model_type, arch: cfg.architectures?.[0], prefix: "model.", readout: "lm_head.weight", noHead: !d.head,
      locate: [["bbox", "框的座標", 4, h.bbox], ["temporal", "開始和結束時間", 2, h.temporal]].map(([name, what, n, w]) => ({ name, what, n, I: w?.intermediate_size ?? 640, conf: w?.confidence_size ?? 256 })) } };
}
/** LongCat 的視覺設定叫 visual_config */
const fromVisualConfig = cfg => cfg.model_type === "pro_v" && cfg.visual_config && !cfg.vision_config ? { ...cfg, vision_config: cfg.visual_config } : cfg;
/** config 裡的 MTP 模組數；各家欄位名稱不同。Inkling 2 的 mtp_config 是 DSpark 類的區塊草稿器，沒有 num_nextn_predict_layers，不算 */
export const mtpCount = c => c.use_mtp === false ? 0
  : c.mtp_num_hidden_layers ?? c.mtp_num_layers ?? c.mtp?.n_layers ?? c.num_mtp_modules ?? c.num_mtp_layers ?? c.num_nextn_predict_layers ?? c.mtp_config?.num_nextn_predict_layers ?? 0;
export function toSpec(cfg) {
  cfg = fromVisualConfig(fromMistralParams(flattenThinker(fromBackbone(cfg))));
  const { c, mt } = mergeText(cfg);
  const arch = (cfg.architectures || [])[0] || mt || "unknown";
  const A = ARCHS.find(a => a.match ? a.match(mt, c, cfg) : (a.modelTypes || []).includes(mt));
  const ctx = { mt, arch, warnings: [] };
  const s = A.spec(c, cfg, ctx);
  Object.assign(s, { family: A.id, arch, mt, warnings: ctx.warnings, cfgType: cfg.model_type || mt, dtype: configDtype(cfg), qm: quantKind(cfg.quantization_config || c.quantization_config || cfg.compression_config) });
  s.mtp ??= mtpCount(c);
  // Cloudflare Clef：joint_head_config.json（模型檔把它放進 config）→ 用 Joint Schema Head 取代 LM Head
  if (cfg.joint_head_config) s.joint = { ...cfg.joint_head_config };
  if (cfg.unused) s.unused = cfg.unused;
  if (cfg.weight_prefix) s.lmPrefix = cfg.weight_prefix;   // 模型檔補的欄位：config 看不出 checkpoint 的權重前綴時才寫
  // vllm-sr 的 d3、MOBIUS-1：decision_config.json（模型檔把它放進 config）→ 不生成文字，最後一個 token 接 255 類的 readout
  if (cfg.decision_config) {
    const d = cfg.decision_config;
    s.decision = { codes: d.codes?.length ?? 255, pooling: d.pooling || "last", temperature: typeof d.temperature === "object" ? "依題型" : d.temperature ?? 1, dtype: d.readout_dtype || "float32",
      many: d.mode === "prefix_bidir",   // MOBIUS-1：文字只讀一次，後面接很多個互相看不到的問題
      transform: d.logit_transform || null,
      bidirectional: d.attention_mode === "noncausal_full_attention" || d.mode === "prefix_bidir" };
    s.bidirectional = s.decision.bidirectional;
    s.mtp = 0;   // checkpoint 沒有 MTP 權重
  }
  if (cfg.outer) {
    s.outer = cfg.outer; s.arch = cfg.outer.arch || arch; s.cfgType = cfg.outer.type; s.decision.locate = cfg.outer.locate;
    if (cfg.outer.noHead) s.warnings.push("框和時間 head 的寬度不在 config.json，先用 SenseNova-Decision-4B 的數值（640 / 256）。");
  }
  return withVision(s, cfg);
}
/** 把 LM Head 和 logits 換成 Joint Schema Head（lm_head.weight 保留，用來查選項詞向量） */
function swapJointHead(g, s) {
  const i = g.c.findIndex(n => n.label === "LM Head");
  if (i < 0) return;
  const x = ["B", "T", s.H], lmPath = g.c[i].w?.[0]?.[0] || null;   // 共用 embedding 時不另外算權重
  const end = g.c[i + 1]?.label === "logits" ? i + 2 : i + 1;
  g.c.splice(i, end - i, jointSchemaHead(s, x, s.joint, { lmPath }),
    op("每個選項一個 logit", { kind: "io", shape: ["B", "O"], sub: "同一題的選項各自做 softmax → 機率" }));
}
/** 把 LM Head 到 logits 換成 code readout（readout.safetensors 裡只有一個 tensor，模板命名為 readout.weight） */
function swapReadout(g, s) {
  const i = g.c.findIndex(n => n.label === "LM Head");
  if (i < 0) return;
  const d = s.decision, logits = g.c.findIndex((n, j) => j > i && n.label === "logits"), end = logits < 0 ? i + 1 : logits + 1;
  const pre = d.many ? ["B", "Q"] : ["B"], out = [...pre, d.codes], mult = d.transform?.multiplier ?? 1, cap = d.transform?.softcap;
  g.c.splice(i, end - i,
    op("取最後一個 token", { kind: "sh", shape: [...pre, s.H], sub: d.many ? "每個問題的最後一個位置（Q = 問題數）" : "prompt 的最後一個位置（pooling = last）" }),
    op("Code Readout", { kind: "emb", shape: out, sub: `Linear ${s.H} → ${d.codes}${d.dtype === "float32" ? " · FP32" : ""} · 每個答案代碼一列`, w: [[s.outer?.readout ?? "readout.weight", [d.codes, s.H]]] }),
    ...(mult === 1 ? [] : [op("× output multiplier", { kind: "ew", shape: out, sub: `logit × ${+mult.toFixed(4)}` })]),
    ...(cap ? [op("logit soft-cap", { kind: "ew", shape: out, sub: `${cap} · tanh(x / ${cap})` })] : []),
    op(d.temperature === 1 ? "softmax" : `÷ ${d.temperature === "依題型" ? "temperature（依題型校正）" : d.temperature} → softmax`, { kind: "sm", shape: out, sub: "沒用到的代碼先遮成 −∞" }),
    op("每個選項一個機率", { kind: "io", shape: out, sub: d.many ? "讀一次文字，同時回答 Q 個問題，不生成文字" : "一次 forward 回答一題，不生成文字" }));
  if (d.locate) g.c.push(par([{ label: "選擇、是非、評分", c: g.c.splice(i) }, ...d.locate.map(t => ({ label: t.what, c: locateHead(s, t) }))]));
}
/** 定位 head（SenseNova-Decision）：prompt 最後放幾個標記 token，每個標記讀出一個 0～1 的座標，全部標記合起來讀出把握 */
function locateHead(s, { name, what, n, I, conf }) {
  const mark = ["B", n, s.H], head = (path, width, slots, title, shape, sub) => grp(title, { kind: "mlp", shape, sub }, [
    normGrp({ norm: "layer", eps: 1e-5 }, "LayerNorm", path + ".norm", mark),
    slots > 1 && op(`接起 ${slots} 個標記`, { kind: "sh", shape: ["B", slots * s.H] }),
    lin("in_proj", path + ".in_proj", slots * s.H, width, slots > 1 ? ["B", slots * s.H] : mark, true), op("SiLU", { kind: "ew", shape: slots > 1 ? ["B", width] : ["B", n, width] }),
    lin("out_proj", path + ".out_proj", width, 1, slots > 1 ? ["B", width] : ["B", n, width], true), op("sigmoid", { kind: "sm", shape })]);
  return [op(`取 ${n} 個標記 token`, { kind: "sh", shape: mark, sub: `${what}各有一個專用 token` }),
    par([{ label: "位置", c: [head(`${name}_head`, I, 1, "座標 head", ["B", n], "每個標記一個 0～1 的值")] },
      { label: "把握", c: [head(`${name}_confidence_head`, conf, n, "信心 head", ["B", 1], "預測和正確答案的重疊程度（IoU）")] }])];
}
export function buildGraph(s) {
  const g = archOf(s).build(s);
  // 模板沒有自己畫 MTP 時，在最後補一個說明節點
  if (s.mtp > 0 && !s.joint && !g.c.some(n => /MTP/.test(n.label || "")))
    g.c.push(op(`MTP 模組 × ${s.mtp}`, { kind: "io", sub: "多預測後面的 token，可當推測解碼的草稿器；權重不計入主模型，未畫出" }));
  if (s.lmPrefix) renamePaths(g, p => {
    if (p.startsWith("model.")) return s.lmPrefix + p.slice(6);
    if (p === "lm_head.weight" && s.lmHead) return s.lmHead;
    return p === "lm_head.weight" && s.lmPrefix.startsWith("language_model.") ? "language_model.lm_head.weight" : p;
  });
  archOf(s).afterRename?.(g, s);   // 不在語言模型前綴底下的部分（例如 LFM3-Omni 的 depth decoder）
  if (s.joint) swapJointHead(g, s);
  if (s.decision) swapReadout(g, s);
  if (s.vis) addVision(g, s);
  else if (s.audio) addAudio(g, s, archOf(s).audio(s));
  if (s.mt === "mistral_large4_text" || s.mt === "nemochonk") renamePaths(g, mistralWeights);
  if (s.outer) renamePaths(g, p => s.outer.prefix + p);
  return g;
}
