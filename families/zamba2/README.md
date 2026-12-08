# Zamba2 Family

Self-contained TensorRT-Model-Connect family for `Zamba2ForCausalLM` checkpoints
(`model_type="zamba2"`), serving the `text_continuation` (`trtmc::TextContinuation`)
Task in BF16 on a single GPU.

## Architecture Summary

- Hybrid Mamba-2 + shared-transformer decoder (`layers_block_type` of `"mamba"` and `"hybrid"`).
- Shared transformer blocks (`num_mem_blocks`) are instantiated once as TensorRT constants and
  reused across hybrid layers, paired with unshared per-layer MLP LoRA adapters and unshared
  output `linear` projections.
- Each hybrid attention block concatenates `[hidden_states, original_hidden_states]`, applies
  RMSNorm, RoPE (when `use_mem_rope=true`), scaled dot-product attention with scaling
  `(attention_head_dim / 2) ** -0.5`, and GEGLU MLP (`gelu`).
- Every layer executes a Mamba-2 mixer with causal depthwise `conv1d`, overflow-safe FP32
  softplus time-step discretization, chunked FP32 SSD scan, and gated group RMSNorm.
- Native C++ runtime implements `trtmc::internal::ITextContinuation`, in-place BF16 KV caches
  for hybrid attention layers, ping-pong BF16/FP32 Mamba-2 conv/SSM states, and a native
  SentencePiece-style BPE tokenizer matching `tokenizer.json`.
