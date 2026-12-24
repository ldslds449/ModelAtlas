/*
 * LongCat 的視覺：Qwen2.5-VL 的 ViT → 殘差量化（RQ）成離散 token → 每一級各查一張 embedding 表再相加
 * 影像因此和文字一樣是「token」，語言模型看到的是查表的結果，不是 ViT 的連續特徵
 */
import { grp, op, renamePaths, res } from "../../lib/graph/ir.js";
import { gatedMlp, lin } from "../../lib/graph/blocks.js";
import qwenVl from "./qwenvl.js";
import { ln } from "./siglip.js";

export default {
  id: "longcat-vision",
  match: (vc, cfg) => cfg.model_type === "pro_v",
  spec(vc, cfg, s) {
    const q = cfg.visual_quantizer_config;
    const v = { ...qwenVl.spec(vc, cfg, s, "qwen2_5_vl"), name: "Qwen2.5-VL ViT + RQ", bridge: vc.bridge_intermediate_size, rq: { depth: q.depth, size: q.codebook_size, dim: q.codebook_dim } };
    s.lmPrefix = null;
    s.unused = [/visual_quantizer\.quantize\.(?:codebook_used|codebooks\.\d+\.(?:embed_ema|cluster_size_ema))$/];   // 訓練 codebook 用的統計
    return v;
  },
  build(s) {
    const v = s.vis, { depth, size, dim } = v.rq, n = "P/4", f = ["I", n, dim], x = ["I", n, s.H];
    const vit = grp("root", {}, qwenVl.build(s).slice(0, -1)), z = "model.visual_model.visual_quantizer", b = "model.visual_bridge_model";
    renamePaths(vit, p => "model.visual_model." + (p.startsWith("visual.merger.") ? p.replace("visual.merger", "discrete_visualBridgeModel") : p.replace("visual.", "discrete_visualModel.")));
    return [...vit.c,
      grp("Residual Quantizer", { kind: "emb", shape: ["I", n, depth], sub: `每個影像位置變成 ${depth} 個離散 code` }, [
        ln("LayerNorm", z + ".quant_conv.0", f), lin("quant_conv.1", z + ".quant_conv.1", dim, dim, f, true), op("activation", { kind: "ew", shape: f }),
        lin("quant_conv.3", z + ".quant_conv.3", dim, dim, f, true),
        op("逐級找最近的 code", { kind: "sm", shape: ["I", n, depth], sub: `${depth} 級，每級 ${size} 個 code；下一級量化上一級剩下的誤差`,
          w: Array.from({ length: depth }, (_, i) => [`${z}.quantize.codebooks.${i}.embed`, [size + 1, dim]]) })]),
      grp("Visual Bridge", { kind: "emb", shape: x, sub: "code → 語言模型的 embedding" }, [
        op("各級查表再相加", { kind: "emb", shape: x, sub: `${depth} × ${size} × ${s.H}`, w: Array.from({ length: depth }, (_, i) => [`${b}.embedding_layers.${i}.weight`, [size, s.H]]) }),
        res(ln("LayerNorm", b + ".transformer_block.post_attention_layernorm", x), gatedMlp({ act: "silu", mlpBias: false }, x, b + ".transformer_block.mlp", v.bridge))]),
      op("影像 token", { kind: "io", shape: x, sub: "每張圖 P/4 個 token" })];
  },
};
