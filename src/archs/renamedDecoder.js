/*
 * 結構就是通用 decoder，只有 config 欄位或權重名稱不同的模型。
 *   exaone       EXAONE 3.x：GPT-2 式的命名（transformer.h.{i}.attn.attention.q_proj、mlp.c_fc_0 …）
 *   molmo3_text  Molmo3：合併的 att_proj / ff_proj，詞表分成原本的和新增的兩塊；另有指點 / 分割用的輸出頭
 *   bienenelfe1  Bienenelfe：router 的偏差放在 moe.router.expert_bias，attention / FFN 後面的 norm 叫 post_attn_norm / post_ffn_norm
 */
import decoder from "./decoder.js";
import { grp, op, par, renamePaths } from "../lib/graph/ir.js";
import { lin, normGrp } from "../lib/graph/blocks.js";

const swap = table => name => table.reduce((n, [a, b]) => n.replace(a, b), name);
const MODELS = {
  exaone: {
    base: "llama",
    config: c => ({ ...c, num_hidden_layers: c.num_hidden_layers ?? c.num_layers, hidden_act: c.hidden_act ?? c.activation_function, rms_norm_eps: c.layer_norm_epsilon }),
    names: swap([[/^model\.embed_tokens\./, "transformer.wte."], [/^model\.norm\./, "transformer.ln_f."], [/^model\.layers\./, "transformer.h."],
      [/\.self_attn\.o_proj\./, ".attn.attention.out_proj."], [/\.self_attn\./, ".attn.attention."], [/\.input_layernorm\./, ".ln_1."], [/\.post_attention_layernorm\./, ".ln_2."],
      [/\.mlp\.gate_proj\./, ".mlp.c_fc_0."], [/\.mlp\.up_proj\./, ".mlp.c_fc_1."], [/\.mlp\.down_proj\./, ".mlp.c_proj."]]),
  },
  bienenelfe1: {
    base: "minicpm5_moe",
    config: c => ({ ...c, use_gated_attention: false }),
    names: swap([[/\.mlp\.gate\.e_score_correction_bias$/, ".moe.router.expert_bias"], [/\.post_self_attn_layernorm\./, ".post_attn_norm."], [/\.post_mlp_layernorm\./, ".post_ffn_norm."]]),
  },
  molmo3_text: {
    base: "qwen3",
    config: c => c,
    names: swap([[/^model\.norm\./, "model.transformer.ln_f."], [/^model\.layers\./, "model.transformer.blocks."],
      [/\.self_attn\.qkv_proj\./, ".att_proj."], [/\.self_attn\.o_proj\./, ".attn_out."], [/\.self_attn\./, "."], [/\.input_layernorm\./, ".attn_norm."], [/\.post_attention_layernorm\./, ".ff_norm."],
      [/\.mlp\.gate_up_proj\./, ".ff_proj."], [/\.mlp\.down_proj\./, ".ff_out."]]),
  },
};

/* Molmo3 的指點頭：先選 patch，再選 patch 內的小格，最後選小格內的位置；另一條分支輸出分割遮罩 */
function pointingHead(s) {
  const { H, point: p } = s, x = ["B", "T", H], Q = ["B", "點數"], v = s.vis, F = v.features.length * v.D, K = p.dim;
  const img = ["I", "P", F], sub = ["I", "P", p.sub];
  return grp("Pointing / Mask Head", { kind: "layer", shape: [...Q, "位置"], sub: "輸出座標和分割遮罩用，一般生成文字時不經過" }, [
    normGrp(s, "RMSNorm", "model.x_norm", x),
    par([
      { label: "1. 選 patch", c: [lin("patch_q", "model.patch_q", H, K, [...Q, H], true), lin("patch_k", "model.patch_k", H, K, ["B", "P", H], true), op("Q · Kᵀ → softmax", { kind: "sm", shape: [...Q, "P"] })] },
      { label: "2. 選 patch 內的小格", c: [
        op("ViT 特徵 + 位置", { kind: "emb", shape: img, w: [["model.subpatch_pos_embed.proj.weight", [F, 3 * K]], ["model.subpatch_pos_embed.proj.bias", [F]]] }),
        lin("subpatch_hidden", "model.subpatch_hidden", F, p.sub, img, true),
        op(`1×1 投影 + ${p.kernel}×${p.kernel} Conv2d`, { kind: "mm", shape: sub, w: [["model.subpatch_conv.proj.weight", [p.sub, F, 1, 1]], ["model.subpatch_conv.proj.bias", [p.sub]],
          ["model.subpatch_conv.conv.weight", [p.sub, p.sub, p.kernel, p.kernel]], ["model.subpatch_conv.conv.bias", [p.sub]]] }),
        lin("subpatch_q", "model.subpatch_q", H, p.sub, [...Q, H], true), op("Q · Kᵀ → softmax", { kind: "sm", shape: [...Q, "小格"] }),
        op("選到的小格 → 下一個 token 的輸入", { kind: "emb", shape: [...Q, H], w: [["model.build_subpatch_embeddings.weight", [H, p.sub]], ["model.build_subpatch_embeddings.bias", [H]]] })] },
      { label: "3. 選小格內的位置", c: [
        op("gate（小格特徵 ⊙ hidden）", { kind: "mm", shape: [...Q, 2 * K], w: [["model.subpatch_loc_k.w_in1.weight", [4 * K, p.sub]], ["model.subpatch_loc_k.w_in2.weight", [4 * K, H]]] }),
        lin("w_out", "model.subpatch_loc_k.w_out", 2 * K, 2 * K, [...Q, 2 * K], true), lin("loc_q", "model.loc_q", H, p.loc, [...Q, H], true),
        op("選到的位置 → 下一個 token 的輸入", { kind: "emb", shape: [...Q, H], w: [["model.build_location_embeddings.weight", [p.loc, H]]] })] },
      { label: "分割遮罩", c: [lin("mask_q", "model.mask_q", H, p.mask, [...Q, H], true),
        op("相鄰 patch 的相似度（Conv2d 3×3）", { kind: "mm", shape: ["I", "P", p.affinity], w: [["model.mask_affinity.conv.weight", [p.affinity, F, 3, 3]], ["model.mask_affinity.conv.bias", [p.affinity]]] }),
        op("逐步修正遮罩", { kind: "ew", shape: ["I", "高", "寬"], sub: `${p.steps} 步` })] },
    ]),
  ]);
}

export default {
  ...decoder,
  id: "renamed-decoder",
  name: "Decoder-only（不同的權重命名）",
  match: undefined,
  modelTypes: Object.keys(MODELS),
  spec(c, cfg, ctx) {
    const M = MODELS[ctx.mt], s = decoder.spec(M.config(c), cfg, { ...ctx, mt: M.base });
    if (ctx.mt === "bienenelfe1") {
      s.qkNorm = true; s.glmNorms = true;
      ctx.warnings.push("Hub 上沒有這個模型的 modeling 程式：權重名稱和 shape 依 safetensors header；router 用 sigmoid、norm 的前後順序是依權重名稱推測的。");
    }
    if (ctx.mt === "molmo3_text") {
      s.fused = true;
      s.newVocab = c.additional_vocab_size ?? 128;
      s.V = c.vocab_size; s.V0 = s.V - s.newVocab;
      s.point = { dim: cfg.patch_position_embedding_size, sub: cfg.subpatch_hidden_size, kernel: cfg.subpatch_conv_kernel, loc: cfg.subpatch_location_size ** 2,
        mask: cfg.point_query_dims.reduce((a, b) => a + b, 0), affinity: cfg.mask_affinity_size ?? 128, steps: cfg.mask_diffusion_steps };
    }
    return s;
  },
  build(s) {
    const g = decoder.build(s);
    renamePaths(g, MODELS[s.mt].names);
    if (s.point) {
      g.c.find(n => n.label === "Token Embedding").w = [["model.transformer.wte.embedding", [s.V0, s.H]], ["model.transformer.wte.new_embedding", [s.newVocab, s.H]]];
      g.c.push(pointingHead(s));
    }
    return g;
  },
};
