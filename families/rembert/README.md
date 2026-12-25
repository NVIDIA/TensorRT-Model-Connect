# RemBERT encoder

This family builds `google/rembert` at revision
`65da5133da36e29dfca67d4f0dd9f7f9db21b563` for `text_to_token_features`.
The strongly typed FP32 TensorRT graph owns the input embedding normalization,
segment-zero embedding, learned projection from the input embedding space into
the transformer width, bidirectional attention, exact GELU, and post-residual
layer normalizations.

The native task currently accepts pretokenized single-sequence IDs. Every
supplied ID is valid, including the padding ID; callers provide an unpadded
sequence. Token types are zero. Results retain the supplied IDs and sequence
indices without inventing source-text offsets. Raw-text tokenization and pair
segment inputs are outside this initial path.

The default dynamic profile covers 1–64 tokens. `max_sequence_length` can
select another upper bound within the learned position capacity. Builds use
one sequence on one GPU without quantization or a KV cache. The checkpoint
archive is read with PyTorch's `weights_only=True`; install this family's
optional `requirements.txt` dependency for builds.

After setting `TRTMC_BINARY`, `TRTMC_RUNTIME_ROOT`, and `TRTMC_REMBERT_MODEL_DIR`, run:

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/rembert/tests --e2e-model rembert -q
```

The oracle compares native token features with the upstream Transformers
reference across multiple dynamic sequence lengths, and checks token mapping
and invalid requests.

## Precision and FP8 study (not shipped)

The default build stays fp32. An fp16 build and a self-quantized FP8 build were
measured on TensorRT 11.5 and are not offered: both change some token rows too
much.

- fp16: every weight in fp16; embeddings, projections, attention and GELU in
  fp16; layer norm statistics in float32; float32 output.
- FP8 (W8A8): query/key/value (one shared input scale), attention output,
  intermediate and output dense of all 32 layers, FP8 e4m3 weights with one
  scale per output channel computed from the checkpoint, static per-tensor
  input scales (`max(abs(input)) / 448` over 160 cnn_dailymail articles cut to
  64 tokens and 32 cut to 512 tokens, no outlier above 20 times the median of
  its kind), fp16 Dequantize. All 128 GEMMs of the plan take FP8 inputs and
  FP8 weights.

Engine time (16 / 64 tokens, default profile):

| GPU | fp32 (default) | fp16 | FP8 |
|---|---|---|---|
| B200 | 4.84 / 5.13 ms | 1.04 / 1.07 ms | 0.98 / 1.02 ms |
| B300 | 4.59 / 4.87 ms | 1.05 / 1.10 ms | 1.15 / 1.15 ms |

Plans: 2,196 MiB (fp32), 1,104 MiB (fp16), 618 MiB (FP8). With a 512-token
profile FP8 is faster than fp16 at 128 / 512 tokens: B200 1.13 / 2.05 ms against
1.36 / 2.82 ms, B300 1.07 / 1.79 ms against 1.31 / 2.79 ms.

Quality against the float32 Transformers encoder on 128 held-out WikiText-2
test paragraphs (96 of 64 tokens, 32 shorter; 7,367 token rows), relative L2 per
token row (B200 / B300 where they differ):

| Build | median | rows above 0.1 | rows above 1.0 | mean cosine | lowest cosine |
|---|---|---|---|---|---|
| fp32 engine | below 0.0001 (worst 0.0012) | 0 | 0 | 1.00000 | 0.999999 |
| PyTorch fp16 (B300) | 0.0030 | 10 | 0 | 0.99995 | 0.877 |
| fp16 engine | 0.0068 / 0.0079 | 20 / 63 | 2 / 3 | 0.99951 / 0.99944 | -0.024 / -0.021 |
| FP8 engine | 0.134 | 6,639 | 66 | 0.978 | -0.122 |

A few tokens of this model are very sensitive to rounding: the fp16 engine
turns 2 to 3 rows into unrelated vectors (cosine near 0), and PyTorch fp16 also
moves one row to cosine 0.88. Running the residual sums and layer norms, the
attention, or GELU in float32 (each, or all three) left the worst row at a
relative error of 1.9 to 2.7. FP8 adds a relative error of about 13% to a typical
row and breaks 66 rows; leaving any one projection kind in fp16 still leaves the
median worst row per text at 0.53 or more. fp16 would be 4.4x to 4.8x faster
and FP8 smaller (and 1.05x to 1.07x of fp16 speed on B200, 0.91x to 0.95x on
B300), but neither keeps every token feature, so the fp32 default stays. NVFP4
was not measured.
