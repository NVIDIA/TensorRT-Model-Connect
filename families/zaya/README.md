# Zaya Model Family

This family supports Zaya causal language models (`model_type: "zaya"`,
`ZayaForCausalLM`), such as `Zyphra/ZAYA1-8B`, through the `text_continuation`
Task API (`trtmc::internal::ITextContinuation`).

## Architecture Highlights

- Compressed Convolutional Attention (CCA) with causal depthwise and grouped
  1D convolutions over projected Q/K states, Q/K residual mixing, and a delayed
  recurrent value state.
- L2 Q/K normalization with learned per-KV-head key scaling and partial RoPE
  (`hybrid` full-causal and `hybrid_sliding` sliding-window layers).
- FP32 residual stream with learned per-channel residual scaling after attention
  and MoE blocks.
- Cross-layer EDA router MLP with balancing biases, an explicit skip expert
  class, and top-1 SwiGLU experts.
- Native C++ byte-fallback BPE tokenizer matching the checkpoint's
  `tokenizer.json` pipeline.

See `NOTICE` in this directory for checkpoint and reference attribution.
