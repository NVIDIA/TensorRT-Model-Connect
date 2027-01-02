# Reformer (`ReformerModelWithLMHead`)

Single-GPU FP32 `text_continuation` family for Hugging Face Reformer causal language models
such as [`google/reformer-enwik8`](https://huggingface.co/google/reformer-enwik8).

## Architecture and Scope

- **Backbone**: two-stream reversible residual layers (`Y_1 = X_1 + Attn(X_2)`,
  `Y_2 = X_2 + FFN(Y_1)`) with `ReLU` feed-forward blocks, 2D axial or standard positional
  embeddings, final `2 * hidden_size` LayerNorm, and biasless LM head.
- **Attention**:
  - `local` layers: causal sliding-chunk attention over
    `[max(0, (q // local_attn_chunk_length - local_num_chunks_before) * local_attn_chunk_length), q]`
    with `K / sqrt(head_dim)` scaling.
  - `lsh` layers: exact shared-QK causal attention with length-and-dim key normalization
    (`eps=1e-6`) and diagonal self-mask `-1e5`, matching `transformers` `ReformerModelWithLMHead`
    for sequences up to `lsh_attn_chunk_length` (256 for `google/reformer-enwik8`).
- **Codec**: character/byte-level encoding (`token_id = byte + 2` for UTF-8 bytes `0..255`,
  `pad_token_id = 0`, `eos_token_id = 2`) with valid UTF-8 decoding.
- **Precision**: fp16 by default, `--precision fp32` for the float32 engine (TF32 disabled);
  fixed-capacity single-sequence float32 KV cache. See [Precision](#precision).
- **Quantization**: `--quantization fp8` (fp16 build) self-quantizes the checkpoint at build
  time. See [FP8 quantization](#fp8-quantization).

## Precision

The fp16 build stores the query, key and value projections, the attention output projection,
both feed-forward projections and the LM head in fp16 and runs those GEMMs in fp16 with fp32
results. The embeddings, layer norms, attention, the two residual streams, the KV cache and the
logits stay fp32, so the native runtime is the same for both precisions. The shared query-key
projection of the LSH layers stays an fp32 GEMM: with it in fp16 or bf16, TensorRT 11.5 computes
wrong LSH attention for `google/reformer-enwik8` (teacher-forced KL 0.10 against Transformers),
while the same rounding in PyTorch changes nothing (KL 1e-9 for fp16, 6e-8 for bf16).

`google/reformer-enwik8`, TensorRT 11.5, 256-row cache, median engine time:

| GPU | Build | Engine | Decode step (256 rows) | Decode step (128 rows) | Prefill (200 tokens) |
|---|---|---|---|---|---|
| B200 | fp32 | 572 MiB | 0.66 ms | 0.58 ms | 2.85 ms |
| B200 | fp16 | 295 MiB | 0.62 ms | 0.54 ms | 0.95 ms |
| B300 | fp32 | 572 MiB | 0.61 ms | 0.54 ms | 2.71 ms |
| B300 | fp16 | 295 MiB | 0.59 ms | 0.53 ms | 0.90 ms |

Decode is bound by kernel launches (about 330 engine layers for the 12 Reformer layers), so fp16
gains 3% to 6% there and 3x on prefill. Native CLI, 200-token prompt and 32 new tokens, time of
the 31 decode steps: B200 22.6 -> 21.5 ms, B300 21.4 -> 20.8 ms.

Teacher forced over 4,080 bytes of the enwik8 test part (16 windows of 256 bytes from the last 5
MB) against Transformers in float32: the fp16 engine has KL 8e-7 to 1.2e-6 and top-1 agreement
99.9%; bits per character 1.3376 to 1.3377 (Transformers 1.3376). The fp16 E2E cases feed the
float32 greedy tokens to the engine and bound the mean KL at 0.001 and the top-1 agreement at 0.95
(measured below 1e-5 and 1.0); the fp32 cases still require the float32 greedy tokens exactly.

## FP8 quantization

`--quantization fp8` (with the default `--precision fp16`) builds FP8 GEMMs from the float32
checkpoint; no FP8 checkpoint exists for Reformer, and no scale is stored in the repository. Both
scales are computed on every build (`quantization.py`):

- weights: one per-tensor scale per projection, `max(abs(weight)) / 448`;
- activations: one static per-tensor scale per projection input, `amax / 448`, where the amax
  comes from a float32 PyTorch pass of the checkpoint over a fixed English text in the module
  (2.4 KB in windows of 256 bytes; the statistic of ModelOpt max calibration).

Recipe (no official FP8 recipe exists for Reformer; it follows the public BERT and GPT recipes):
the query, key and value projections of the local-attention layers, the value projection of the
LSH layers, the attention output projection and both feed-forward projections of all 12 layers
(66 GEMMs), W8A8 with an fp16 Dequantize. The LSH shared query-key projection stays fp32 (see
[Precision](#precision)); the embeddings, layer norms, attention, residual streams and LM head
keep their fp16-build precision. No calibrated scale is above 20x the median of its kind.

TensorRT 11.5, 256-row cache, median engine time (fp16 rows from the table above):

| GPU | Build | Engine | Decode step (256 rows) | Decode step (128 rows) | Prefill (200 tokens) |
|---|---|---|---|---|---|
| B200 | fp16 | 295 MiB | 0.62 ms | 0.54 ms | 0.95 ms |
| B200 | FP8 | 161 MiB | 0.57 ms | 0.51 ms | 0.86 ms |
| B300 | fp16 | 295 MiB | 0.59 ms | 0.53 ms | 0.90 ms |
| B300 | FP8 | 161 MiB | 0.56 ms | 0.50 ms | 0.84 ms |

FP8 is 1.05x to 1.08x the fp16 decode step and 1.08x to 1.11x its prefill, with an engine 0.54x
the size. In the native CLI (200-token prompt, 32 new tokens) the 31 decode steps take the same
time as fp16 (B200 21.3 vs 21.5 ms, B300 20.9 vs 20.8 ms): host work per step hides the gain.

Teacher forced over the same 4,080 enwik8 test bytes against Transformers in float32: FP8 has KL
0.00097 and top-1 agreement 98.7% on B200 and B300; bits per character 1.3363 (fp16 1.3376 to
1.3377, Transformers 1.3376); no NaN. Scales calibrated on 64 enwik8 training windows instead of
the built-in text give nearly the same KL (0.00093 vs 0.00096 on B200). The FP8 E2E cases
(`reformer-enwik8-fp8`) feed the float32 greedy tokens to the engine and bound the mean KL at 0.003
and the top-1 agreement at 0.9 (measured 0.0002 to 0.0004 and 1.0); with all activation scales x0.3
the KL is 0.008 to 0.016 and with x0.1 1.7 to 2.4, so both fail.

NVFP4 was measured and is not offered: with the feed-forward projections in NVFP4 (the others
FP8) the KL is 0.0058, 6x FP8 (all projections NVFP4: 0.0104); the decode step is 1.02x (B200)
and 1.05x (B300) FP8, the 200-token prefill 0.68x and 0.92x, and on B200 the prefill logits do
not match the decode logits.
