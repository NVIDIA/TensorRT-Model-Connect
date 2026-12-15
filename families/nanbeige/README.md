# Nanbeige Family

Self-contained TensorRT-Model-Connect family for `NanbeigeForCausalLM` checkpoints
(`model_type="nanbeige"`), serving the `text_continuation` (`trtmc::TextContinuation`)
Task in BF16 on a single GPU.

## Architecture Summary

- Looped decoder-only Transformer (`num_loops` passes over `num_hidden_layers` physical decoder
  layers, producing `num_loops * num_hidden_layers` logical KV-cache layers).
- Physical layer weights (`input_layernorm`, `q/k/v/o_proj`, `post_attention_layernorm`,
  `gate/up/down_proj`) and final `model.norm` are instantiated once as TensorRT constants and
  reused across all loop passes.
- Supports explicit `head_dim` independent of `hidden_size // num_attention_heads` (for example,
  `Nanbeige4.3-3B` uses `hidden_size=3072`, `num_attention_heads=48`, `num_key_value_heads=8`,
  `head_dim=128`, `num_loops=2` over 22 physical layers / 44 KV-cache layers).
- Applies `model.norm` at the end of every loop when `skip_loop_final_norm=false` (default) or
  only after the final loop when `skip_loop_final_norm=true`.
- Each decoder layer uses pre-attention RMSNorm, GQA with RoPE (`1 / sqrt(head_dim)` scaling),
  SwiGLU MLP (`silu`), and in-place BF16 KV caches (`add_kv_cache_update`).
- Native C++ runtime implements `trtmc::internal::ITextContinuation`, in-place BF16 KV caches
  for all logical loop layers, and a native Metaspace-BPE tokenizer with byte fallback matching
  `tokenizer.json`.

## Bundle Trust Boundary

Serialized `.trtmc` bundles contain a TensorRT engine plan (`engine.plan`). Following the
repository's local-bundle trust boundary, callers must only load bundles built locally or
obtained through a trusted, authenticated channel before passing them to the runtime for
TensorRT engine deserialization.
