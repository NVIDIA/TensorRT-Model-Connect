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
