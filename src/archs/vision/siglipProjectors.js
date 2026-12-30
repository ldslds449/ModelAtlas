/*
 * SigLIP ViT + 各家自己的 projector：
 *   paddleocr_vl      attention 加 2D RoPE；2×2 patch 合併 → 兩層 MLP
 *   granite_docling   2×2 patch 合併 → 單一線性投影 + 三次 LayerNorm；另有 DeepStack
 *   minicpmv4_7       在 ViT 中間先合併一次 2×2（vit_merger），最後再合併一次，共 16 個 patch → 1 個 token
 *   minicpmo          視覺和 minicpmv4_7 相同（權重名稱不同），另有 Whisper 聲音編碼器和語音輸出（見 ../audio.js）
 *   granite4_vision   8 個 QFormer projector，把 ViT 不同深度的特徵送到語言模型的不同層
 */
import { op, grp, par, res } from "../../lib/graph/ir.js";
import { attnGrp, lin, mlp2 } from "../../lib/graph/blocks.js";
import { addSpeech, ttsSpec, whisperAudio } from "../audio.js";
import { siglipSpec, siglipEmbed, siglipLayers, ln } from "./siglip.js";

const TYPES = ["paddleocr_vl", "granite_docling", "minicpmv4_7", "minicpmo", "granite4_vision"];
const P2 = "P/4", merge2 = (shape, sub) => op("2×2 相鄰 patch 接起來", { kind: "sh", shape, sub });

function paddle(s, v) {
  const x = ["I", "P", v.D], p = "visual.vision_model", m = ["I", P2, 4 * v.D], q = "mlp_AR";
  return [...siglipEmbed(v, p, x), siglipLayers(v, p, x, { rope: true }), ln("LayerNorm (post)", p + ".post_layernorm", x, v.eps),
    grp("Multi-modal Projector", { kind: "emb", shape: ["I", P2, s.H], sub: `${4 * v.D} → ${4 * v.D} → ${s.H}` }, [
      ln("LayerNorm", q + ".pre_norm", x), merge2(m),
      lin("linear_1", q + ".linear_1", 4 * v.D, 4 * v.D, m, true), op("GELU", { kind: "ew", shape: m }), lin("linear_2", q + ".linear_2", 4 * v.D, s.H, m, true)]),
    op("影像 token", { kind: "io", shape: ["I", P2, s.H], sub: "每張圖 P/4 個 token" })];
}

function graniteDocling(s, v) {
  const x = ["I", "P", v.D], p = "model.vision_model", m = ["I", P2, 4 * v.D], out = ["I", P2, s.H], c = p + ".connector", n = v.deepstack.length;
  return [...siglipEmbed(v, p, x), siglipLayers(v, p, x),
    n && grp(`DeepStack × ${n}`, { kind: "emb", shape: out, sub: `第 ${v.deepstack.join("、")} 層的輸出各自合併，加到語言模型前 ${n} 層` }, [
      grp("DeepStack Merger", { kind: "emb", shape: out, repeat: n, rvar: "k", to: [`語言模型第 ${v.deepstack.map((_, i) => i).join("、")} 層的 hidden state`] }, [
        merge2(m), ln("LayerNorm", c + ".coarse.deepstack_mergers.{k}.layer_norm", m),
        lin("linear_1", c + ".coarse.deepstack_mergers.{k}.linear_1", 4 * v.D, s.H, m, true), op("GELU", { kind: "ew", shape: out }),
        lin("linear_2", c + ".coarse.deepstack_mergers.{k}.linear_2", s.H, s.H, out, true)])]),
    ln("LayerNorm (post)", p + ".post_layernorm", x, v.eps),
    grp("Connector", { kind: "emb", shape: out, sub: `${4 * v.D} → ${s.H}` }, [
      ln("LayerNorm", c + ".ln_in", x), merge2(m, "pixel shuffle，scale 2"),
      lin("projection", c + ".coarse.projection", 4 * v.D, s.H, m, false),
      ln("LayerNorm", c + ".ln_mid", out), op("GELU", { kind: "ew", shape: out }),
      lin("mlp_fc2", c + ".mlp_fc2", s.H, s.H, out, false), ln("LayerNorm", c + ".ln_out", out)]),
    op("影像 token", { kind: "io", shape: out, sub: "每張圖 P/4 個 token" })];
}

function minicpm(s, v) {
  const omni = v.type === "minicpmo", p = omni ? "vpm" : "model.vision_tower", g = p + ".vit_merger", x = ["I", "P", v.D], y = ["I", P2, v.D], m = ["I", P2, 4 * v.D], z = ["I", "P/16", 4 * v.D], I = 4 * v.I;
  const first = v.insertAt + 1, q = omni ? "resampler.mlp.0" : "model.merger.mlp.0";
  return [...siglipEmbed(v, p, x), siglipLayers(v, p, x, { count: first }),
    grp("ViT Merger", { kind: "emb", shape: y, sub: "在 ViT 中間先把 2×2 個 patch 併成 1 個，後面的層只算 1/4 的 token" }, [
      res(ln("LayerNorm", g + ".layer_norm1", x, v.eps),
        attnGrp(v, x, { P: g + ".self_attn", names: { q: "q_proj", k: "k_proj", v: "v_proj", o: "out_proj" }, bias: { qkv: true, o: true },
          title: "Window Attention", mask: ["+ window mask", "只看同一個 2×2 區塊內的 patch"] })),
      merge2(m), ln("LayerNorm", g + ".pre_norm", m, v.eps),
      lin("linear_1", g + ".linear_1", 4 * v.D, I, m, true), op("GELU", { kind: "ew", shape: ["I", P2, I] }), lin("linear_2", g + ".linear_2", I, v.D, ["I", P2, I], true)]),
    siglipLayers(v, p, y, { start: first, count: v.depth - first }), ln("LayerNorm (post)", p + ".post_layernorm", y, v.eps),
    grp("Merger", { kind: "emb", shape: ["I", "P/16", s.H], sub: `再合併一次 2×2 → ${s.H}` }, [
      merge2(z), ln("LayerNorm", q + ".pre_norm", z),
      lin("linear_1", q + ".linear_1", 4 * v.D, 4 * v.D, z, true), op("GELU", { kind: "ew", shape: z }), lin("linear_2", q + ".linear_2", 4 * v.D, s.H, z, true)]),
    op("影像 token", { kind: "io", shape: ["I", "P/16", s.H], sub: "每 16 個 patch 1 個 token" })];
}

/** window QFormer：每個 window 的 query 對該 window 的 patch 做 cross-attention，8×8 個 patch → 4×4 個 token */
function granite4Vision(s, v) {
  const p = "model.vision_tower.vision_model", x = ["I", "P", v.D], { q, side: Q, win: W } = v, w = ["W", W * W, v.D], y = ["W", Q * Q, v.D];
  const n = `P/${(W / Q) ** 2}`, out = ["I", n, s.H], a = { ...v, nh: q.nh, nkv: q.nh, hd: v.D / q.nh, act: q.act };
  const projectors = (title, path, routes, sampled) => grp(title, { kind: "emb", shape: out, repeat: routes.length, rvar: "k",
    sub: routes.map(([from, to]) => `ViT 第 ${from} 層 → 語言模型第 ${to} 層`).filter((t, i, all) => all.indexOf(t) === i).join("；"), to: [`語言模型第 ${routes.map(r => r[1]).join("、")} 層的 hidden state`] }, [
    ln("LayerNorm", `${path}.norm`, x),
    par([
      { label: "Query", c: [op(sampled, { kind: "sh", shape: y }), op("+ query", { kind: "emb", shape: y, sub: "learned", w: [[`${path}.query`, [1, Q * Q, v.D]]] })] },
      { label: "Patch", c: [op(`切成 ${W}×${W} window`, { kind: "sh", shape: w }), op("+ 位置嵌入", { kind: "emb", shape: w, sub: "learned", w: [[`${path}.image_positions`, [1, W * W, v.D]]] })] }]),
    ln("LayerNorm", `${path}.qformer.layernorm`, y, q.eps),
    grp("QFormer Layer", { kind: "layer", shape: y, repeat: q.depth, rvar: "i", sub: "post-norm" }, ["attention", "crossattention"].flatMap(name => {
      const l = `${path}.qformer.encoder.layer.{i}.${name}`, cross = name === "crossattention";
      return [res(attnGrp(a, y, { P: l + ".attention", names: { q: "query", k: "key", v: "value", o: "dense" }, oPath: l + ".output.dense", bias: { qkv: true, o: true },
        title: cross ? "Cross-Attention" : "Query Self-Attention", memory: cross ? w : undefined, mask: ["不加 mask", cross ? "query 讀同一個 window 的 patch" : "同一個 window 的 query 互相看得到"] })),
        ln("LayerNorm", l + ".output.LayerNorm", y, q.eps)];
    }).concat([res(mlp2(a, y, { P: `${path}.qformer.encoder.layer.{i}`, up: "intermediate_query.dense", down: "output_query.dense", I: q.I })),
      ln("LayerNorm", `${path}.qformer.encoder.layer.{i}.output_query.LayerNorm`, y, q.eps)])),
    op("拼回整張圖", { kind: "sh", shape: ["I", n, v.D] }), lin("out_linear", `${path}.out_linear`, v.D, s.H, ["I", n, v.D], true)]);
  return [...siglipEmbed(v, p, x), siglipLayers(v, p, x),
    projectors("Layerwise Projector", "model.layerwise_projectors.{k}", v.layerwise, "內插縮小"),
    projectors("Spatial Projector", "model.spatial_projectors.{k}", v.spatial, "每 2×2 取一個 patch，四組各取不同角落"),
    op("+ image_newline", { kind: "emb", shape: out, sub: "每一列 token 的結尾插入一個", w: [["model.image_newline", [s.H]]] }),
    op("影像 token", { kind: "io", shape: out, sub: "輸入層的佔位是 0，特徵在各層加進去" })];
}

export default {
  id: "siglip-projectors",
  match: (vc, cfg) => TYPES.includes(cfg.model_type),
  spec(vc, cfg, s, mt) {
    const v = { ...siglipSpec(vc), type: mt, name: "SigLIP ViT" };
    if (mt === "paddleocr_vl") {
      v.positions = (Math.floor(vc.image_size / vc.patch_size)) ** 2;   // 384 / 14 取整 = 27
      s.unused = ["visual.vision_model.head.", "visual.vision_model.embeddings.packing_position_embedding."];   // checkpoint 有存，但執行時不用
    }
    if (mt === "granite_docling") v.deepstack = vc.deepstack_visual_indexes ?? [];
    if (mt === "minicpmv4_7" || mt === "minicpmo") v.insertAt = cfg.insert_layer_id ?? 6;
    if (mt === "minicpmo") {
      s.lmHead = "llm.lm_head.weight";
      s.mtp = 0;   // config 有寫，但 checkpoint 沒有 MTP 權重
      if (cfg.init_audio !== false && cfg.audio_config) v.audio = { ...cfg.audio_config, pool: cfg.audio_pool_step ?? 1, chunk: cfg.audio_chunk_length ?? 0 };
      if (cfg.init_tts !== false && cfg.tts_config) s.tts = ttsSpec(cfg.tts_config);
      // checkpoint 有存，但執行時不用：沒有語者向量（num_spk_embs = 0），投影後用 L2 正規化，Llama 直接吃 embedding
      s.unused = ["tts.projector_spk.", "tts.projector_spk_norm.", "tts.projector_semantic_norm.", "tts.model.embed_tokens."];
    }
    if (mt === "granite4_vision") {
      const q = cfg.qformer_config, layer = i => i < 0 ? vc.num_hidden_layers + 1 + i : i;   // hidden_states[0] 是 embedding
      [v.side, v.win] = cfg.downsample_rate.split("/").map(Number);
      v.q = { nh: q.num_attention_heads, depth: q.num_hidden_layers, I: q.intermediate_size, act: q.hidden_act, eps: q.layer_norm_eps };
      v.layerwise = cfg.deepstack_layer_map.map(([from, to]) => [layer(from), to]);
      v.spatial = cfg.use_spatial_sampling ? cfg.spatial_target_layers.map(to => [layer(cfg.spatial_vision_layer), to]) : [];
      s.unused = ["model.vision_tower.vision_model.head.", "model.vision_tower.vision_model.post_layernorm."];   // 直接取各層的 hidden state，不經過最後的 norm 和 pooling head
    }
    return v;
  },
  build: s => ({ paddleocr_vl: paddle, granite_docling: graniteDocling, minicpmv4_7: minicpm, minicpmo: minicpm, granite4_vision: granite4Vision })[s.vis.type](s, s.vis),
  audio: s => whisperAudio(s, s.vis.audio),
  output: (root, s) => s.tts && addSpeech(root, s),
};
