# Llama 4

Self-contained TensorRT-Model-Connect family for `Llama4ForConditionalGeneration`
(`model_type: "llama4"`), targeting Llama 4 Scout (`Llama-4-Scout-17B-16E-Instruct`)
on a single GPU in native BF16 precision.

## Supported tasks and precision

- Task: `images_text_to_text` (default)
- Precision: `bf16` (native checkpoint BF16 weights with explicit FP32 accumulations
  for RMSNorm, QK L2Norm, LayerNorm, complex 1D/2D RoPE, NoPE attention temperature
  tuning, attention scores/softmax/values, GELU, SiLU, router Top-K/sigmoid, and
  output logits)
- Parallelism: single GPU (`tensor_parallel_size=1`, `context_parallel_size=1`,
  `max_batch_size=1`)

## Architecture

- Vision encoder (`vision.plan`): 34-layer ViT with unfold patch embedding, learned
  CLS and positional embeddings, 2D interleaved complex RoPE, exact erf GELU MLP,
  0.5x pixel-shuffle adapter (`Llama4VisionPixelShuffleMLP`), and linear
  `multi_modal_projector`.
- Multi-stage language decoder (`decoder_0.plan`, ...): 48-layer hybrid iRoPE / NoPE
  top-1 Mixture-of-Experts decoder (16 routed experts + shared expert per layer),
  partitioned into 2-layer TensorRT engine stages with in-place static BF16 KV cache
  and dual prefill/decode optimization profiles. Token embeddings (`embeddings.bf16`)
  are gathered on the host and fused with projected vision tile embeddings.
- Native C++ runtime (`trtmc_model_llama4`): exact Llama 4 `o200k` byte-level BPE
  tokenizer (`ignore_merges: true`), structured chat prompt encoder rejecting literal
  reserved control tokens, tiled antialiased bilinear image preprocessor matching
  `Llama4ImageProcessorFast`, and greedy decoding through the public C/C++
  `ImagesTextToText` Task SDK.

Built with Llama. See the checkpoint's `LICENSE` (bundled as `checkpoint-LICENSE.txt`)
for checkpoint license terms, [NOTICE](NOTICE) for third-party notices, and the
repository root `ASSET_LICENSES.md` for test-asset license terms.
