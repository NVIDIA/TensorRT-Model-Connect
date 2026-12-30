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

## Performance

The projections run as BF16 GEMMs (FP32 accumulation, BF16 output) and the
engine is built at TensorRT builder optimization level 3. Before, the graph
cast both inputs of every GEMM to FP32 and was built at level 1. The
language-model head keeps FP32 inputs. TensorRT 11.5, `max_sequence_length` 4096, same-job medians:

| GPU | Build | Decode step at position 64 | 64-token prefill chunk | Decode (tokens/s) | Plan |
|---|---|---:|---:|---:|---:|
| B200 | before | 12.18 ms | 24.15 ms | 82.1 | 19.1 GiB |
| B200 | this build | 10.87 ms | 17.09 ms | 91.1 | 16.3 GiB |
| B300 | before | 11.98 ms | 21.94 ms | 83.9 | 19.1 GiB |
| B300 | this build | 10.62 ms | 16.60 ms | 93.2 | 16.4 GiB |

Decode tokens/s is for a request with a 32-token prompt and 128 new tokens.
On 32 held-out WikiText-2 passages (256 tokens each) the KL divergence to
Transformers BF16 stays 0.0010 and the perplexity stays 4.03.

## FP8

`quantization="fp8"` quantizes the BF16 checkpoint while the engine is built
(W8A8, per-tensor scales, see `quantization.py`). FP8 GEMMs replace the Mamba-2
`in_proj` and `out_proj` of every layer, the output `linear` of every hybrid
layer, and the q, k, v, o, fused gate/up and down projections of the shared
transformer blocks. Each run of a shared block has its own static activation
scale and all runs of a block read one FP8 weight. The per-run gate/up LoRA
adapters and the language-model head stay as in the default build. The
activation scales come from `fp8_activation_scales.json` (`calibrate_scales.py`,
max calibration over 256 English text samples of up to 1,024 tokens; no input
has an outlier above 20 times the median of its kind). The default build stays
unquantized.

TensorRT 11.5, `max_sequence_length` 4096, same-job medians:

| GPU | Build | Decode step at position 64 | 64-token prefill chunk | Decode (tokens/s) |
|---|---|---:|---:|---:|
| B200 | default (BF16) | 10.87 ms | 17.09 ms | 91.1 |
| B200 | FP8 | 9.14 ms (1.19x) | 15.48 ms (1.10x) | 107.9 |
| B300 | default (BF16) | 10.62 ms | 16.60 ms | 93.2 |
| B300 | FP8 | 8.64 ms (1.23x) | 14.39 ms (1.15x) | 115.8 |

The plan shrinks from 16.3 GiB to 7.6 GiB. On 32 held-out WikiText-2 passages
(256 tokens each), the KL divergence to Transformers BF16 goes from 0.0010 to
0.0212, top-1 agreement is 94.9%, and perplexity goes from 4.033 to 4.039.
The FP8 premerge case checks the answer of both SDKs, the BF16 logit gap of
each generated token and the KL along a teacher-forced continuation.

NVFP4 of the same projections (block-16 FP4 weights and activations; the
fused gate/up kept FP8) is not offered: its decode step is slower than FP8
(11.67 ms on B200, 11.25 ms on B300; 0.77x and 0.75x of FP8 in the same job)
and its KL to BF16 is 0.211, ten times the FP8 KL (top-1 agreement 84%).
