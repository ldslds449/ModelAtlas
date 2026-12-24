/*
 * DeepSeek-OCR 的 DeepEncoder（Unlimited-OCR / Unlimited-SVG 沿用）：兩個 ViT 串聯
 *   SAM ViT-B  1024×1024 → 64×64 個 patch，多數層只做 14×14 的 window attention；neck + 兩次 stride 2 的 Conv 縮成 16×16
 *   CLIP-L     直接吃 SAM 的 16×16 特徵（自己的 patch embedding 不用），256 個 token 之間做 global attention
 * 兩邊的輸出接起來（1024 + 1024）→ 一個線性層 → 語言模型
 */
import { op, grp, res } from "../../lib/graph/ir.js";
import { attnGrp, layerStack, lin, mlp2 } from "../../lib/graph/blocks.js";
import { ln } from "./siglip.js";

export default {
  id: "deep-encoder",
  match: vc => !!(vc.width?.sam_vit_b && vc.width?.["clip-l-14-224"]),
  spec(vc, cfg, s) {
    const a = vc.width.sam_vit_b, b = vc.width["clip-l-14-224"], patch = 16, grid = vc.image_size / patch;
    s.unused = [...(s.unused ?? []), "model.vision_model.embeddings.patch_embedding.", "model.vision_model.embeddings.position_ids"];   // CLIP 直接用 SAM 的特徵
    return { name: "DeepEncoder（SAM + CLIP）", D: `${a.width} / ${b.width}`, depth: a.layers + b.layers, size: vc.image_size, patch, grid, window: null, samWindow: 14,
      sam: { D: a.width, nh: a.heads, nkv: a.heads, hd: a.width / a.heads, layers: a.layers, global: a.global_attn_indexes, I: 4 * a.width, act: "gelu", neck: 256, down: a.downsample_channels },
      clip: { D: b.width, nh: b.heads, nkv: b.heads, hd: b.width / b.heads, layers: b.layers, I: 4 * b.width, act: "quick_gelu", positions: (b.image_size / b.patch_size) ** 2 + 1 },
      projIn: cfg.projector_config?.input_dim ?? b.width + a.downsample_channels.at(-1) };
  },
  build(s) {
    const v = s.vis, a = v.sam, b = v.clip, G = v.grid, g = G / 4, n = g * g, W = v.samWindow;
    const x = ["I", G, G, a.D], flat = ["I", G * G, a.D], p = "model.sam_model", c = "model.vision_model", y = ["I", n + 1, b.D];
    const conv = (label, path, i, o, k, size, bias = false) => op(label, { kind: "mm", shape: ["I", o, size, size], sub: `${i} → ${o}`,
      w: [[path + ".weight", [o, i, k, k]], ...(bias ? [[path + ".bias", [o]]] : [])] });
    const samLayer = (type, start, count, index) => {
      const l = `${p}.blocks.${index}`, rel = 2 * (type === "window" ? W : G) - 1;
      return grp("SAM Layer", { kind: "layer", shape: flat, repeat: count, rvar: "i", sub: type === "window" ? `window ${W}×${W}` : "看整張圖" }, [
        res(ln("LayerNorm", l + ".norm1", flat),
          attnGrp(a, flat, { P: l + ".attn", names: { q: "q", k: "k", v: "v", o: "proj" }, fused: "qkv", bias: { qkv: true, o: true }, title: "Vision Attention",
            scoreBias: op("+ 相對位置分數", { kind: "rope", shape: ["I", a.nh, G * G, G * G], sub: "高、寬各一張表", w: [[l + ".attn.rel_pos_h", [rel, a.hd]], [l + ".attn.rel_pos_w", [rel, a.hd]]] }),
            mask: type === "window" ? ["+ window mask", `同一個 ${W}×${W} window 內雙向`] : ["不加 mask", "整張圖的 patch 互相看得到"] })),
        res(ln("LayerNorm", l + ".norm2", flat), mlp2(a, flat, { P: l + ".mlp", up: "lin1", down: "lin2", I: a.I })),
      ]);
    };
    const t = c + ".transformer.layers.{i}", merged = ["I", n, v.projIn], out = ["I", n, s.H];
    return [
      op("pixel_values", { kind: "io", shape: ["I", 3, v.size, v.size], sub: `一張全圖 ${v.size}×${v.size}，需要時再加上切塊` }),
      grp("SAM ViT-B", { kind: "layer", shape: ["I", a.down.at(-1), g, g], sub: "先看局部細節，再縮小 16 倍" }, [
        op("Patch Embedding (Conv2d)", { kind: "mm", shape: x, sub: `${v.patch}×${v.patch} patch`, w: [[p + ".patch_embed.proj.weight", [a.D, 3, v.patch, v.patch]], [p + ".patch_embed.proj.bias", [a.D]]] }),
        op("+ Position Embedding", { kind: "rope", shape: x, sub: "learned", w: [[p + ".pos_embed", [1, G, G, a.D]]] }),
        layerStack(Array.from({ length: a.layers }, (_, i) => a.global.includes(i) ? "global" : "window"), samLayer, { prefix: p + ".blocks", x: flat }),
        grp("Neck", { kind: "mm", shape: ["I", a.neck, G, G] }, [
          conv("Conv2d 1×1", p + ".neck.0", a.D, a.neck, 1, G),
          op("LayerNorm2d", { kind: "norm", shape: ["I", a.neck, G, G], w: [[p + ".neck.1.weight", [a.neck]], [p + ".neck.1.bias", [a.neck]]] }),
          conv("Conv2d 3×3", p + ".neck.2", a.neck, a.neck, 3, G),
          op("LayerNorm2d", { kind: "norm", shape: ["I", a.neck, G, G], w: [[p + ".neck.3.weight", [a.neck]], [p + ".neck.3.bias", [a.neck]]] })]),
        conv("Conv2d 3×3（stride 2）", p + ".net_2", a.neck, a.down[0], 3, G / 2),
        conv("Conv2d 3×3（stride 2）", p + ".net_3", a.down[0], a.down[1], 3, g),
      ]),
      grp("CLIP-L", { kind: "layer", shape: y, sub: `輸入是 SAM 的 ${g}×${g} 特徵，不是原圖` }, [
        op("攤平 + [CLS]", { kind: "sh", shape: y, w: [[c + ".embeddings.class_embedding", [b.D]]] }),
        op("+ Position Embedding", { kind: "rope", shape: y, sub: "learned", w: [[c + ".embeddings.position_embedding.weight", [b.positions, b.D]]] }),
        ln("LayerNorm (pre)", c + ".pre_layrnorm", y, 1e-5),
        grp("Vision Layer", { kind: "layer", shape: y, repeat: b.layers, rvar: "i" }, [
          res(ln("LayerNorm", t + ".layer_norm1", y, 1e-5),
            attnGrp(b, y, { P: t + ".self_attn", names: { q: "q", k: "k", v: "v", o: "out_proj" }, fused: "qkv_proj", bias: { qkv: true, o: true }, title: "Vision Attention", mask: ["不加 mask", "所有 token 互相看得到"] })),
          res(ln("LayerNorm", t + ".layer_norm2", y, 1e-5), mlp2(b, y, { P: t + ".mlp", up: "fc1", down: "fc2", I: b.I })),
        ]),
      ]),
      op("接起來：CLIP（去掉 [CLS]）+ SAM", { kind: "sh", shape: merged, sub: `${b.D} + ${a.down.at(-1)}` }),
      lin("projector", "model.projector.layers", v.projIn, s.H, merged, true),
      op("每一列後面加換行向量、最後加分隔向量", { kind: "emb", shape: ["I", g * (g + 1) + 1, s.H], w: [["model.image_newline", [s.H]], ["model.view_seperator", [s.H]]] }),
      op("影像 token", { kind: "io", shape: ["I", g * (g + 1) + 1, s.H], sub: `${v.size}×${v.size} 的全圖只用 ${g * (g + 1) + 1} 個 token` }),
    ];
  },
};
