import { makeKv } from "../lib/kvcache.js";
import { grp, op, res, root } from "../lib/graph/ir.js";
import { actName, attnGrp, embedding, layerStack, lin, lmHead, mlp2, normGrp } from "../lib/graph/blocks.js";

function mamba(s, x, path) {
  const { H, mambaHeads, mambaWidth, stateSize, groups, kernel, convBias, bias } = s;
  const channels = mambaWidth + 2 * groups * stateSize;
  const mixed = ["B", "T", channels], state = ["B", "T", mambaWidth];
  const conv = [[path + ".conv1d.weight", [channels, 1, kernel]]];
  if (convBias) conv.push([path + ".conv1d.bias", [channels]]);
  return grp("Mamba-2", { kind: "attn", shape: x }, [
    lin("in_proj", path + ".in_proj", H, mambaWidth + channels + mambaHeads, x, bias),
    op("Split → gate, xBC, Δ", { kind: "sh", shape: mixed }),
    op("Depthwise causal Conv1d", { kind: "mm", shape: mixed, w: conv }),
    op(actName(s.mambaAct), { kind: "ew", shape: mixed }),
    op("Selective state-space scan", { kind: "mm", shape: state, sub: "依 token 更新狀態，保留 D 的直接路徑",
      w: ["dt_bias", "A_log", "D"].map(name => [path + "." + name, [mambaHeads]]) }),
    op("Gate + grouped RMSNorm", { kind: "norm", shape: state, w: [[path + ".norm.weight", [mambaWidth]]] }),
    lin("out_proj", path + ".out_proj", mambaWidth, H, state, bias),
  ]);
}

function experts(s, x, path) {
  const { H, moe: { E, I, k, sharedI }, latent, mlpBias } = s;
  const width = latent ?? H, routed = ["B", "T", width];
  return grp("MoE", { kind: "mlp", shape: x, sub: `${E} experts · top-${k}` }, [
    lin("router", path + ".gate", H, E, x, false),
    op("sigmoid → top-k", { kind: "sm", shape: ["B", "T", k],
      w: latent || s.routerBias ? [[path + ".gate.e_score_correction_bias", [E]]] : undefined }),
    latent && lin("fc1_latent_proj", path + ".fc1_latent_proj", H, latent, x, mlpBias),
    grp("Expert", { kind: "mlp", shape: routed, repeat: E, rvar: "e" }, [
      mlp2(s, routed, { P: path + ".experts.{e}", up: "up_proj", down: "down_proj", I, bias: false }),
    ]),
    op("加權相加", { kind: "ew", shape: routed }),
    latent && lin("fc2_latent_proj", path + ".fc2_latent_proj", latent, H, routed, mlpBias),
    mlp2(s, x, { P: path + ".shared_experts", up: "up_proj", down: "down_proj", I: sharedI, bias: mlpBias, title: "Shared Expert" }),
    op("加上 shared expert 輸出", { kind: "ew", shape: x }),
  ]);
}

export default {
  id: "nemotron",
  name: "Nemotron Hybrid",
  modelTypes: ["nemotron_h"],
  spec(c) {
    const codes = { mamba: "M", moe: "E", attention: "*", mlp: "-" };
    const layerTypes = c.layers_block_type?.map(type => codes[type]) ?? [...c.hybrid_override_pattern];
    return {
      H: c.hidden_size, L: c.num_hidden_layers ?? layerTypes.length, I: c.intermediate_size, V: c.vocab_size, maxPos: c.max_position_embeddings,
      nh: c.num_attention_heads, nkv: c.num_key_value_heads, hd: c.head_dim, tie: c.tie_word_embeddings ?? false,
      act: c.mlp_hidden_act ?? "relu2", norm: "rms", eps: c.layer_norm_epsilon, layerTypes,
      mambaHeads: c.mamba_num_heads, mambaWidth: c.mamba_num_heads * c.mamba_head_dim, mambaAct: c.mamba_hidden_act ?? "silu",
      groups: c.n_groups, stateSize: c.ssm_state_size, kernel: c.conv_kernel, convBias: c.use_conv_bias,
      bias: c.use_bias, mlpBias: c.mlp_bias ?? false, latent: c.moe_latent_size, routerBias: c.router_correction_bias,   // 模型檔補的欄位：checkpoint 有存、但 config 看不出來
      moe: { E: c.n_routed_experts, I: c.moe_intermediate_size, k: c.num_experts_per_tok, sharedI: c.moe_shared_expert_intermediate_size },
      ffnTypes: layerTypes.map(type => type === "E" ? "moe" : type === "-" ? "dense" : null),
    };
  },
  build(s) {
    const x = ["B", "T", s.H], prefix = "backbone.layers";
    const layer = (type, start, count, index) => {
      const path = `${prefix}.${index}`, mixer = path + ".mixer";
      const blocks = {
        M: () => mamba(s, x, mixer),
        E: () => experts(s, x, mixer),
        "*": () => attnGrp(s, x, { P: mixer, names: { q:"q_proj", k:"k_proj", v:"v_proj", o:"o_proj" }, causal: true, bias: {} }),
        "-": () => mlp2(s, x, { P: mixer, up: "up_proj", down: "down_proj", I: s.I, bias: s.mlpBias }),
      };
      return grp("Nemotron Layer", { kind: "layer", shape: x, repeat: count, rvar: "i" }, [
        res(normGrp(s, "RMSNorm", path + ".norm", x), blocks[type]()),
      ]);
    };
    return root(op("input_ids", {kind:"io",shape:["B","T"]}), embedding(s, x, "backbone.embeddings.weight"),
      layerStack(s.layerTypes, layer, { x, prefix }), normGrp(s, "Final RMSNorm", "backbone.norm_f", x),
      lmHead(s, x), op("logits", {kind:"io",shape:["B","T",s.V]}));
  },
  kv(s) {
    const attentionLayers = s.layerTypes.filter(type => type === "*").length;
    const mambaLayers = s.layerTypes.filter(type => type === "M").length;
    const channels = s.mambaWidth + 2 * s.groups * s.stateSize;
    return makeKv([{ name: "Attention", layers: attentionLayers, elems: 2 * s.nkv * s.hd, what: "K + V" }], [
      { name: "Mamba", layers: mambaLayers, bytes: 4 * s.mambaWidth * s.stateSize + 2 * channels * s.kernel, what: "FP32 SSM + BF16 卷積" },
    ], { mha: 4 * attentionLayers * s.nh * s.hd });
  },
};
