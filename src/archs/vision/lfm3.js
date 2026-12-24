/* LFM3-VL 的視覺編碼器：和語言模型同一個想法，卷積層和 attention 層交替，卷積換成 2D 的 3×3 depthwise */
import { op, grp, res } from "../../lib/graph/ir.js";
import { actName, attnGrp, gatedMlp, layerStack, lin, normGrp } from "../../lib/graph/blocks.js";
import { lfmLayers, lfmSpec } from "../lfm.js";
import { ln } from "./siglip.js";

export default {
  id: "lfm3-vision",
  match: vc => vc.model_type === "lfm3_vl_vision",
  spec(vc, cfg) {
    const ac = cfg.audio_encoder_config;
    return { audio: ac && { ch: ac.conv_channels, mel: ac.num_mel_bins, lfm: { ...lfmSpec(ac.text_config, null, { mt: ac.text_config.model_type }), sliding: ac.sliding_window } },
      name: "LFM3 Vision", H: vc.hidden_size, I: vc.intermediate_size, depth: vc.num_hidden_layers, nh: vc.num_attention_heads, nkv: vc.num_key_value_heads,
      hd: vc.hidden_size / vc.num_attention_heads, act: "silu", norm: "rms", eps: vc.norm_eps, qkNorm: true, types: vc.layer_types, kernel: vc.conv_kernel_size,
      patchIn: vc.in_channels * vc.temporal_patch_size * vc.patch_size ** 2, patch: vc.patch_size, ropeTheta: vc.rope_parameters?.rope_theta,
      ropeSub: "axial：高、寬各用一半維度", merge: cfg.downsample_factor ?? vc.spatial_merge_size, projI: cfg.projector_hidden_size, projAct: cfg.projector_hidden_act, projBias: cfg.projector_bias ?? true, projEps: cfg.projector_layer_norm_eps };
  },
  build(s) {
    const v = s.vis, p = "model.vision_tower", x = ["I", "P", v.H], m4 = v.merge ** 2, Pm = `P/${m4}`, names = { gate: "w1", up: "w3", down: "w2" };
    const layer = (type, start, count, index) => {
      const l = `${p}.layers.${index}`, conv = type === "conv";
      const mixer = conv ? grp("Spatial Convolution", { kind: "attn", shape: x, sub: "只混合相鄰的 patch" }, [
        lin("in_proj", l + ".conv.in_proj", v.H, 3 * v.H, x, false), op("Split → B, C, x", { kind: "sh", shape: x }), op("B ⊙ x", { kind: "ew", shape: x }),
        op("Depthwise Conv2d", { kind: "mm", shape: x, sub: `${v.kernel}×${v.kernel}，雙向`, w: [[l + ".conv.spatial_conv.weight", [v.H, 1, v.kernel, v.kernel]]] }),
        op("C ⊙ conv(B ⊙ x)", { kind: "ew", shape: x }), lin("out_proj", l + ".conv.out_proj", v.H, v.H, x, false)])
        : attnGrp(v, x, { P: l + ".self_attn", names: { q: "q_proj", k: "k_proj", v: "v_proj", o: "out_proj" }, qkNormSuffix: "_layernorm", rope: true, bias: {},
          title: "Vision Attention", mask: ["不加 mask", "同一張圖的 patch 互相看得到"] });
      return grp(conv ? "Vision Convolution Layer" : "Vision Layer", { kind: "layer", shape: x, repeat: count, rvar: "i" }, [
        res(normGrp(v, "RMSNorm", l + ".operator_norm", x), mixer), res(normGrp(v, "RMSNorm", l + ".ffn_norm", x), gatedMlp(v, x, l + ".feed_forward", v.I, names))]);
    };
    const merged = ["I", Pm, m4 * v.H], mid = ["I", Pm, v.projI], q = "model.multi_modal_projector";
    return [
      op("pixel_values", { kind: "io", shape: ["I", "P", v.patchIn], sub: `${v.patch}×${v.patch} 的 patch，每 2 幀一組` }),
      lin("patchifier", p + ".patchifier", v.patchIn, v.H, ["I", "P", v.patchIn], false),
      layerStack(v.types, layer, { prefix: p + ".layers", x }),
      normGrp(v, "Final RMSNorm", p + ".embedding_norm", x),
      grp("Multi-modal Projector", { kind: "emb", shape: ["I", Pm, s.H] }, [
        ln("LayerNorm", q + ".layer_norm", x, v.projEps), op(`${v.merge}×${v.merge} 相鄰 patch 接起來`, { kind: "sh", shape: merged }),
        lin("linear_1", q + ".linear_1", m4 * v.H, v.projI, merged, v.projBias), op(actName(v.projAct), { kind: "ew", shape: mid }),
        lin("linear_2", q + ".linear_2", v.projI, s.H, mid, v.projBias)]),
      op("影像 token", { kind: "io", shape: ["I", Pm, s.H], sub: `每張圖 ${Pm} 個 token` }),
    ];
  },
  /** LFM3-Omni 的聲音分支：頻譜 → 三次 stride 2 的 Conv → 一疊 LFM2 → projector */
  audio(s) {
    const { ch, mel, lfm } = s.vis.audio, H = lfm.H, p = "model.audio_encoder", d = p + ".downsample", q = "model.audio_projector";
    const x = ["B", "A", H], y = ["B", "A", s.H], at = n => ["B", ch, mel / n, `frames/${n}`];
    const conv = (label, name, shape, w, sub) => op(label, { kind: "mm", shape, sub, w: [[`${d}.${name}.weight`, w], [`${d}.${name}.bias`, [w[0]]]] });
    const silu = shape => op("SiLU", { kind: "ew", shape });
    const layers = { ...lfm, layerTypes: lfm.layerTypes.map(t => t === "full_attention" ? "sliding_attention" : t) };   // 編碼器一律用 sliding window
    return [
      op("input_features", { kind: "io", shape: ["B", mel, "frames"], sub: `${mel} 個 mel 頻帶` }),
      grp("Downsampler", { kind: "emb", shape: x, sub: "時間和頻率各縮 8 倍，8 個 frame → 1 個 token" }, [
        conv("Conv2d", "conv_in", at(2), [ch, 1, 3, 3], `3×3 · stride 2 · 1 → ${ch}`), silu(at(2)),
        ...["mid", "end"].flatMap((name, i) => [conv("Depthwise Conv2d", "conv_" + name, at(4 << i), [ch, 1, 3, 3], "3×3 · stride 2"),
          conv("Pointwise Conv2d", "lin_" + name, at(4 << i), [ch, ch, 1, 1], "1×1"), silu(at(4 << i))]),
        op("攤平頻率", { kind: "sh", shape: ["B", ch * mel / 8, "A"], sub: `${ch} × ${mel / 8}，A = frames/8` }),
        conv("Pointwise Conv1d", "lin_out", x, [H, ch * mel / 8, 1], `${ch * mel / 8} → ${H}`)]),
      lfmLayers(layers, x, p + ".lfm.layers"),
      normGrp(lfm, "Final RMSNorm", p + ".lfm.embedding_norm", x),
      grp("Audio Projector", { kind: "emb", shape: y, sub: `${H} → ${s.H}` }, [
        ln("LayerNorm", q + ".layer_norm", x, 1e-5), lin("linear_1", q + ".linear_1", H, s.H, x, true), op("GELU", { kind: "ew", shape: y }),
        lin("linear_2", q + ".linear_2", s.H, s.H, y, true)]),
      op("聲音 token", { kind: "io", shape: y, sub: "每 8 個 frame 1 個 token" }),
    ];
  },
};
