// Mistral 的 consolidated checkpoint 使用原始模型的權重命名。
export function mistralWeights(name) {
  if (name === "lm_head.weight") return "output.weight";
  return name
    .replace(/^model\.language_model\./, "")
    .replace(/^embed_tokens\./, "tok_embeddings.")
    .replace(/^model\.vision_tower\./, "vision_encoder.")
    .replace(/^model\.multi_modal_projector\.patch_merger\./, "patch_merger.")
    .replace(/^model\.multi_modal_projector\.norm\./, "pre_mm_projector_norm.")
    .replace(/^model\.multi_modal_projector\.linear_1\./, "vision_language_adapter.w_in.")
    .replace(/^model\.multi_modal_projector\.linear_2\./, "vision_language_adapter.w_out.")
    .replace(/\.self_attn\./, ".attention.")
    .replace(/\.attention\.(q_proj|k_proj|v_proj|o_proj|kv_a_proj_with_mqa|kv_a_layernorm|kv_b_proj)\./,
      (_, projection) => ".attention." + ({
        q_proj: "wq", k_proj: "wk", v_proj: "wv", o_proj: "wo", kv_a_proj_with_mqa: "wkv_a_with_mqa",
        kv_a_layernorm: "kv_a_norm", kv_b_proj: "wkv_b",
      })[projection] + ".")
    .replace(/\.softmax_scaling\.(scale|bias)$/, (_, kind) => ".ssmax_scaling." + (kind === "scale" ? "s" : "b"))
    .replace(/\.input_layernorm\./, ".attention_norm.")
    .replace(/\.post_attention_layernorm\./, ".ffn_norm.")
    .replace(/\.mlp\.(?=gate\.weight|experts\.|shared_experts\.)/, ".")
    .replace(/\.mlp\./, ".feed_forward.")
    .replace(/\.(gate_proj|down_proj|up_proj)\.weight$/,
      (_, projection) => "." + ({ gate_proj: "w1", down_proj: "w2", up_proj: "w3" })[projection] + ".weight");
}
