# DeepSeek-V4 (`deepseek_v4`)

Self-contained TensorRT-Model-Connect family for `DeepseekV4ForCausalLM`
(e.g., `deepseek-ai/DeepSeek-V4-Flash-0731`) serving the `text_continuation`
task (`trtmc::TextContinuation`) on a single GPU.

## Architecture & Precision

- **Native checkpoint packing**: Routed MoE experts (256 experts/layer, top-6)
  remain packed in native MXFP4 (E2M1 two-per-byte + UE8M0 per-32 block scales)
  and are gathered per active `top_k` expert before unpacking so inactive
  experts are never materialized or constant-folded to BF16. Attention and
  shared-expert 128×128 block-FP8 weights remain packed as FP8 E4M3 with UE8M0
  scales. Norms, hyper-connections, attention sinks, compressors, router gates,
  and LM head execute with explicit FP32 boundaries and BF16 activations.
- **Host-side tables**: `embed.weight` and Hash-MoE `tid2eid` lookup tables are
  stored in the bundle and gathered on the host per token.
- **Multi-stage sequential plans**: Decoder layers are partitioned into
  sequential single-token stage plans (`stage_0.plan`, ...) so peak build-time
  and load-time serialization overhead stays bounded to one stage (in addition
  to host embedding and routing tables) while all stages remain resident on GPU.
- **Attention & state**: Supports all three DeepSeek-V4 attention layer types
  (`sliding_attention`, `compressed_sparse_attention` with overlap compressor
  and Lightning Indexer, and `heavily_compressed_attention`), interleaved
  partial RoPE (plain + YaRN), inverse RoPE on attention outputs, learnable
  attention sinks, grouped low-rank output projection, Manifold-Constrained
  Hyper-Connections (mHC with Sinkhorn-Knopp), and Hash-MoE / TopK-MoE routing.

## Trust Model & Notices

- Like all TensorRT-Model-Connect families, serialized TensorRT plans inside
  `.bundle` archives are locally built trusted artifacts deserialized through
  the shared `ITrtBackend::create_module` contract (`core/runtime/tensorrt/trt_backend.cpp`);
  each loaded stage is checked for exact input/output tensor names, static shapes,
  and dtypes before execution.
- Third-party attribution and the upstream MIT license notice for tokenizer
  split patterns and adapted test fixtures are recorded in `families/deepseek_v4/NOTICE`.

## Hardware Requirement

`deepseek-ai/DeepSeek-V4-Flash-0731` requires a single GPU with sufficient HBM
for the natively packed MXFP4/FP8 stage engines (validated on a single NVIDIA
GB300 GPU); GPUs with less available HBM than the packed weights cannot host the
model on one card.
