import { grp, op, par, res, root } from "../lib/graph/ir.js";

const branch = (...c) => ({ c });
const step = (label, kind, shape, sub) => op(label, { kind, shape, sub });
const norm = (label, shape) => step(label, "norm", shape);

export function gemmaMtp() {
  const target = ["B", 1, "H_target"], x = ["B", 1, "H_draft"];
  const q = ["B", "N_q", 1, "D_head"], logits = ["B", 1, "V"];
  return root(
    par([
      branch(step("最新 token embedding", "emb", target)),
      branch(step("主模型或上一步草稿 hidden", "io", target, "後續步驟讀取上一步的 post_projection")),
    ]),
    step("串接 embedding 與 hidden", "sh", ["B", 1, "2 × H_target"]),
    step("pre_projection", "emb", x, "2 × H_target → H_draft"),
    grp("Gemma 4 Assistant decoder layer", { kind: "layer", shape: x, repeat: 4, rvar: "i" }, [
      res(norm("Input RMSNorm", x),
        grp("Attention：讀取目標模型的 KV", { kind: "attn", shape: x }, [
          par([
            branch(step("q_proj → 拆成 query heads", "emb", q),
              norm("Q RMSNorm", q), step("Query RoPE", "rope", q)),
            branch(op("讀取共用 K、V", { kind: "io", shape: ["B", "N_kv", "S", "D_head"], from: ["目標模型提供的 K、V"] })),
          ]),
          step("QKᵀ → mask → softmax", "attn", ["B", "N_q", 1, "S"], "依層類型套用局部視窗或全域 mask"),
          step("Attention 權重 × V", "attn", q),
          step("合併 heads → o_proj", "emb", x),
        ]),
        norm("Post-attention RMSNorm", x)),
      res(norm("Pre-FFN RMSNorm", x),
        grp("Gated MLP", { kind: "mlp", shape: x }, [
          par([branch(step("gate_proj → GELU", "mlp", ["B", 1, "I"])), branch(step("up_proj", "emb", ["B", 1, "I"]))]),
          step("逐元素相乘 → down_proj", "mlp", x),
        ]),
        norm("Post-FFN RMSNorm", x)),
      step("Layer scale", "ew", x),
    ]),
    norm("Final RMSNorm", x),
    par([
      branch(op("post_projection", { kind: "emb", shape: target, to: ["下一個草稿步驟的 hidden 輸入"] })),
      branch(step("LM head", "emb", logits, "啟用 ordered embeddings 時，先選詞彙群集，再計算候選詞的 logits"),
        step("選出草稿 token", "io", ["B", 1])),
    ]),
    step("目標模型批次驗證", "io", null, "重複草稿步驟以累積候選序列，再交給主模型驗證"));
}

export function qwenNextMtp() {
  const x = ["B", 1, "H"], q = ["B", "N_q", 1, "D_head"], kv = ["B", "N_kv", 1, "D_head"];
  return root(
    par([
      branch(step("最新 token → 共用 embedding", "emb", x), norm("pre_fc_norm_embedding", x)),
      branch(step("主模型或上一步草稿 hidden", "io", x), norm("pre_fc_norm_hidden", x)),
    ]),
    step("串接 embedding 與 hidden", "sh", ["B", 1, "2 × H"]),
    step("mtp.fc", "emb", x, "2 × H → H"),
    grp("MTP decoder block", { kind: "layer", shape: x }, [
      res(norm("Input RMSNorm", x),
        grp("Gated Full Attention", { kind: "attn", shape: x }, [
          par([
            branch(step("q_proj → 拆出 Q 與 output gate", "emb", q),
              norm("Q RMSNorm", q), step("Q partial RoPE", "rope", q)),
            branch(step("k_proj", "emb", kv), norm("K RMSNorm", kv), step("K partial RoPE", "rope", kv)),
            branch(step("v_proj", "emb", kv)),
          ]),
          op("MTP KV cache", { kind: "io", from: ["MTP block 的 K、V"], to: ["同一 MTP block 的後續草稿步驟"] }),
          step("QKᵀ → causal mask → softmax", "attn", ["B", "N_q", 1, "S"]),
          step("Attention 權重 × V", "attn", q),
          step("乘上 sigmoid(output gate) → o_proj", "emb", x),
        ])),
      res(norm("Post-attention RMSNorm", x),
        grp("MoE", { kind: "mlp", shape: x }, [
          par([
            branch(step("Router → softmax → top-k", "attn", ["B", 1, "K"]),
              step("Routed experts → 依路由權重加總", "mlp", x)),
            branch(step("Shared expert → sigmoid gate 加權", "mlp", x)),
          ]),
          step("合併 routed 和 shared 輸出", "ew", x),
        ])),
    ]),
    op("mtp.norm", { kind: "norm", shape: x, to: ["下一個草稿步驟的 hidden 輸入"] }),
    step("共用 LM head", "emb", ["B", 1, "V"]),
    step("選出草稿 token", "io", ["B", 1]),
    step("目標模型批次驗證", "io", null, "重複草稿步驟以累積候選序列，再交給主模型驗證"));
}
