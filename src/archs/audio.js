/*
 * 聲音編碼器（Whisper 式）和語音輸出，給多個架構共用：
 *   qwenAudio     Qwen3-Omni 的 AuT：3 個 stride 2 的 Conv2d + transformer；LLaDA3.0-Live 沿用同一個編碼器，只有權重名稱不同
 *   whisperAudio  Whisper 原本的 2 層 Conv1d + transformer，後面接 projector 和平均池化（MiniCPM-o）
 *   ttsDecoder    MiniCPM-o 的語音輸出：小型 Llama，讀語言模型的文字和 hidden state，產生聲音 token
 * addAudio 把只有聲音、沒有圖片的模型接上聲音分支；有圖片的模型由 vision/index.js 的 addVision 接。
 */
import { grp, op, par, res } from "../lib/graph/ir.js";
import { attnGrp, gatedMlp, lin, mlp2, normGrp } from "../lib/graph/blocks.js";

const names = { q: "q_proj", k: "k_proj", v: "v_proj", o: "out_proj" };

/** o = {p 權重前綴, conv 卷積層的名稱, post 最後一個 LayerNorm 的名稱, position 位置編碼的說明, projector [[路徑, 輸入, 輸出], [路徑, 輸入, 輸出]]} */
export function qwenAudio(c, { p, conv, post, position, projector: [a1, a2] }) {
  const D = c.d_model, nh = c.encoder_attention_heads, F = c.encoder_ffn_dim, C = c.downsample_hidden_size;
  const mel = c.num_mel_bins, l = p + ".layers.{i}", A = "A", x = ["B", A, D], flat = C * Math.ceil(mel / 8);
  const a = { norm: "layer", eps: 1e-5, nh, nkv: nh, hd: D / nh }, label = path => path.split(".").slice(/\d$/.test(path) && /\.\d+$/.test(path) ? -2 : -1).join(".");
  return [
    op("input_features", { kind: "io", shape: ["B", mel, "frames"], sub: `${mel} 維 log-mel 頻譜，每秒 100 幀；每 ${c.n_window * 2} 幀切成一塊` }),
    ...[1, 2, 3].map(i => op(`Conv2d ${i}（stride 2）+ GELU`, { kind: "mm", shape: ["B", C, `${mel}/${2 ** i}`, `frames/${2 ** i}`], sub: `3×3 · ${i === 1 ? 1 : C} → ${C}`,
      w: [[`${p}.${conv}${i}.weight`, [C, i === 1 ? 1 : C, 3, 3]], [`${p}.${conv}${i}.bias`, [C]]] })),
    lin("conv_out", p + ".conv_out", flat, D, ["B", A, flat], false),
    op("+ 正弦位置編碼", { kind: "rope", shape: x, sub: position }),
    grp("Audio Encoder Layer", { kind: "layer", shape: x, repeat: c.encoder_layers, rvar: "i", sub: `${nh} heads · 只在同一個視窗內互相看` }, [
      res(normGrp(a, "LayerNorm", l + ".self_attn_layer_norm", x),
        attnGrp(a, x, { P: l + ".self_attn", names, rope: false, causal: false, bias: { qkv: true, o: true },
          title: "Audio Attention", mask: ["+ 視窗 mask", `每 ${c.n_window_infer} 幀一個視窗，視窗內雙向`] })),
      res(normGrp(a, "LayerNorm", l + ".final_layer_norm", x),
        lin("fc1", l + ".fc1", D, F, x, true), op("GELU", { kind: "ew", shape: ["B", A, F] }), lin("fc2", l + ".fc2", F, D, ["B", A, F], true)),
    ]),
    normGrp(a, "LayerNorm", `${p}.${post}`, x),
    lin(label(a1[0]), a1[0], a1[1], a1[2], x, true), op("GELU", { kind: "ew", shape: ["B", A, a1[2]] }),
    lin(label(a2[0]), a2[0], a2[1], a2[2], ["B", A, a2[1]], true),
    op("音訊 token", { kind: "io", shape: [A, a2[2]], sub: "約每秒 12.5 個 token（時間軸縮成 1/8）" }),
  ];
}

/** MiniCPM-o：Whisper encoder → 兩層 MLP → 每 pool 個位置平均成 1 個 token */
export function whisperAudio(s, c) {
  const D = c.d_model, nh = c.encoder_attention_heads, mel = c.num_mel_bins, H = s.H, p = "apm", l = p + ".layers.{i}", q = "audio_projection_layer";
  const F = "frames/2", x = ["B", F, D], y = ["B", F, H], out = ["B", "A", H], a = { norm: "layer", eps: 1e-5, nh, nkv: nh, hd: D / nh, act: c.activation_function };
  const conv = (i, inD, shape, sub) => op(`Conv1d ${i} + GELU`, { kind: "mm", shape, sub: `kernel 3 · ${sub} · ${inD} → ${D}`, w: [[`${p}.conv${i}.weight`, [D, inD, 3]], [`${p}.conv${i}.bias`, [D]]] });
  return [
    op("input_features", { kind: "io", shape: ["B", mel, "frames"], sub: `${mel} 維 log-mel 頻譜，每秒 100 幀` }),
    conv(1, mel, ["B", D, "frames"], "stride 1"), conv(2, D, ["B", D, F], "stride 2"),
    op("+ Position Embedding", { kind: "rope", shape: x, sub: `最多 ${c.max_source_positions} 個位置（30 秒）`, w: [[p + ".embed_positions.weight", [c.max_source_positions, D]]] }),
    grp("Audio Encoder Layer", { kind: "layer", shape: x, repeat: c.encoder_layers, rvar: "i", sub: `${nh} heads` }, [
      res(normGrp(a, "LayerNorm", l + ".self_attn_layer_norm", x),
        attnGrp(a, x, { P: l + ".self_attn", names, bias: { qkv: true, k: false, o: true }, title: "Audio Attention",
          mask: c.chunk ? ["+ 分段 mask", `每 ${c.chunk} 秒一段，只看自己這段和之前的`] : ["不加 mask", "整段聲音互相看得到"] })),
      res(normGrp(a, "LayerNorm", l + ".final_layer_norm", x), mlp2(a, x, { P: l, up: "fc1", down: "fc2", I: c.encoder_ffn_dim }))]),
    normGrp(a, "LayerNorm", p + ".layer_norm", x),
    grp("Audio Projector", { kind: "emb", shape: out, sub: `${D} → ${H}` }, [
      lin("linear1", q + ".linear1", D, H, x, true), op("ReLU", { kind: "ew", shape: y }), lin("linear2", q + ".linear2", H, H, y, true),
      op(`每 ${c.pool} 個位置取平均`, { kind: "ew", shape: out, sub: "AvgPool1d" })]),
    op("聲音 token", { kind: "io", shape: out, sub: `每秒 ${100 / 2 / c.pool} 個 token` }),
  ];
}

/** MiniCPM-o 的 tts_config → 畫圖需要的欄位；backbone 是 LlamaConfig，沒寫的欄位用 Transformers 的預設值 */
export const ttsSpec = t => ({ H: t.hidden_size, I: t.intermediate_size, L: t.num_hidden_layers, nh: t.num_attention_heads, nkv: t.num_key_value_heads,
  hd: t.hidden_size / t.num_attention_heads, act: "silu", norm: "rms", eps: 1e-6, ropeTheta: 10000, text: t.num_text_tokens, codes: t.num_audio_tokens });

export function ttsDecoder(s, t) {
  const p = "tts", x = ["B", "S", t.H], h = ["B", "S", s.H], l = p + ".model.layers.{i}", q = p + ".projector_semantic", w = p + ".head_code.0.parametrizations.weight";
  return grp("Speech Decoder", { kind: "emb", shape: ["B", "S", t.codes], sub: `${t.L} 層的小型 Llama，一次產生 1 個聲音 token` }, [
    par([
      { label: "文字", c: [op("Text Embedding", { kind: "emb", shape: x, sub: `${t.text} × ${t.H}：要唸的 token`, w: [[p + ".emb_text.weight", [t.text, t.H]]] })] },
      { label: "HIDDEN", c: [
        op("語言模型最後一層的 hidden state", { kind: "sh", shape: h, sub: "帶著語氣和前後文" }),
        lin("linear1", q + ".linear1", s.H, t.H, h, true), op("ReLU", { kind: "ew", shape: x }), lin("linear2", q + ".linear2", t.H, t.H, x, true),
        op("L2 正規化", { kind: "norm", shape: x })] },
      { label: "已產生的聲音", c: [op("Audio Code Embedding", { kind: "emb", shape: x, sub: `${t.codes} × ${t.H}：前一步的聲音 token`, w: [[p + ".emb_code.0.weight", [t.codes, t.H]]] })] },
    ]),
    op("文字 + hidden，後面接聲音 token", { kind: "sh", shape: x, sub: "S = 文字長度 + 已產生的聲音 token 數" }),
    grp("Speech Decoder Layer", { kind: "layer", shape: x, repeat: t.L, rvar: "i" }, [
      res(normGrp(t, "RMSNorm", l + ".input_layernorm", x), attnGrp(t, x, { P: l + ".self_attn", names: { ...names, o: "o_proj" }, rope: true, causal: true, bias: {} })),
      res(normGrp(t, "RMSNorm", l + ".post_attention_layernorm", x), gatedMlp(t, x, l + ".mlp", t.I))]),
    normGrp(t, "Final RMSNorm", p + ".model.norm", x),
    op("Audio Code Head", { kind: "emb", shape: ["B", "S", t.codes], sub: `Linear ${t.H} → ${t.codes}，weight norm（長度和方向分開存）`, w: [[w + ".original0", [t.codes, 1]], [w + ".original1", [t.codes, t.H]]] }),
  ]);
}

/** 語言模型的輸出分成文字和語音兩條 */
export function addSpeech(root, s) {
  const i = root.c.findIndex(n => n.label === "LM Head");
  root.c.push(par([{ label: "文字", c: root.c.splice(i) }, { label: "語音", c: [ttsDecoder(s, s.tts),
    op("聲音 token", { kind: "io", shape: ["B", "S"], sub: "交給另外存放的聲碼器（flow matching + HiFT）還原成波形，未畫出" })] }]));
}

/** 只有聲音、沒有圖片的模型：輸入改成「文字」「聲音」兩條分支 */
export function addAudio(root, s, nodes) {
  const i = root.c.findIndex(n => n.label === "Token Embedding"), x = root.c[i].shape;
  root.c[0].sub = "文字裡有聲音的佔位 token";
  root.c.splice(0, i + 1, par([{ label: "文字", c: root.c.slice(0, i + 1) }, { label: "聲音", c: nodes }]),
    op("合併", { kind: "ew", shape: x, sub: "用聲音特徵取代對應的佔位 token" }));
}
