# Qwen4-MoE

Self-contained TensorRT-Model-Connect family for `Qwen4MoeForConditionalGeneration`
(`model_type: "qwen4_moe"`), targeting checkpoints such as
[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).

## Supported tasks and precision

- Tasks: `images_text_to_text` (default), `video_text_to_text`, `text_continuation`
- Precision: `bf16` (native checkpoint precision with explicit FP32 accumulations
  for RMSNorm, LayerNorm, softmax, attention scoring, RoPE, Gated DeltaNet
  recurrent state, MoE router selection, PLE dilated convolution, and output logits)
- The family command also accepts FP16 compute, with either the original checkpoint or the mixed NVFP4 checkpoint. See the [Edge and native build recipe](edge_llm/README.md) for dispatch and validation limits.
- Parallelism: single GPU (`tensor_parallel_size=1`, `context_parallel_size=1`,
  `max_batch_size=1`)
- Visual profile and scratch space: visual token budget matches `max_input_length`
  (`min(4096, max_sequence_length - 1)`); the 38.15 GiB host PLE lexical table is
  extracted into an owner-only directory under the system temporary directory
  (overrideable with `TMPDIR`) and removed on teardown.

## Architecture

- Vision encoder (`visual.plan`): 27-block ViT with 3D Conv patch embedding,
  bilinearly interpolated learned positional embeddings, 2D axial RoPE, and a
  PatchMerger projecting merged visual tokens into the language model width.
- Language decoder: 4-stream hyper-connection residual backbone combining
  Gated DeltaNet (`linear_attention`) layers, Qwen Sparse Attention (`full_attention`
  / `indexed_attention`) layers with compressed block indexers and interleaved
  M-RoPE, a Per-Layer Embedding (PLE) lexical n-gram lookup stage (`ngram_bf16.bin`
  streamed from host storage), and sparse top-k Mixture-of-Experts (`expert.plan`
  with per-expert BF16 binary sections).
- Native C++ runtime: segment-based anti-injection Qwen4 chat encoder and BPE
  tokenizer, Qwen2VL/Qwen3VL bicubic image/video preprocessing, M-RoPE position
  indexing, and seeded SplitMix64 sampling through the public C/C++ Task SDK.

See [NOTICE](NOTICE) and the repository root `ASSET_LICENSES.md` for checkpoint
and test-asset license terms.
