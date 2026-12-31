# YOSO

Native fp16 (default) or FP32 masked-token vocabulary logits for `uw-madison/yoso-4096` at revision
`51a64263ef39d9e633f821a13ec9fafe5711061f`.

The checkpoint uses deterministic expectation attention. The graph normalizes
queries and keys, computes `(1 - acos(q @ k.T) / pi) ** hash_code_len`, multiplies
values by those probabilities, and normalizes each context vector. It implements
the trained MLM transform and vocabulary decoder. It uses no stochastic hashes
or custom GPU kernels.

Supply pretokenized IDs to `masked_text_to_token_scores`. Every supplied ID is
valid, including the padding ID; all token types are zero. Learned positions
start at 2, matching YOSO's embedding offset. The checkpoint tokenizer metadata
establishes mask ID 50264. Output rows contain raw vocabulary logits for those
mask positions in sequence order. The tokenizer's declared `name_or_path`
identifies the score vocabulary (`roberta-base` for the pinned checkpoint).

The default dynamic profile covers 1–64 tokens. `max_sequence_length` can raise
the build profile to the 4096-position checkpoint capacity. Raw-text tokenization,
stochastic hashing, the optional convolution branch, quantization,
batching, and KV caches are not supported.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/yoso/tests --e2e-model yoso -q
```

Set `TRTMC_YOSO_MODEL_DIR`, `TRTMC_BINARY`, and `TRTMC_RUNTIME_ROOT` to the pinned
checkpoint, native CLI, and DSO directory. The checkpoint directory must include
`tokenizer.json`, `tokenizer_config.json`, and `special_tokens_map.json`.
The E2E compares every returned
vocabulary logit with Transformers at multiple lengths and checks mask mapping
and invalid requests. The selected E2E exercises lengths up to 64, not 4096.

## Precision

`--precision fp16` is the default; `--precision fp32` builds the previous FP32
engine (TF32 off). The fp16 engine keeps the weights, embeddings, residual
stream, projections, attention and head in fp16; layer-norm statistics and the
unit-length normalization of queries, keys and attention outputs run in float32,
the cosine is clamped to [-1, 1] before `acos`, and the logits leave the engine
as float32, so the runtime is unchanged.

Engine GPU time per call (median, one sequence, TensorRT 11.5.0.63):

| GPU | Profile | FP32 | fp16 | Speedup |
|---|---|---|---|---|
| B200 | 64 tokens (default) | 1.65 ms | 0.54 ms | 3.1x |
| B200 | 512 tokens | 5.21 ms | 1.13 ms | 4.6x |
| B200 | 4096 tokens | 62.5 ms | 21.3 ms | 2.9x |
| B300 | 64 tokens (default) | 1.58 ms | 0.57 ms | 2.8x |
| B300 | 512 tokens | 5.08 ms | 1.10 ms | 4.6x |
| B300 | 4096 tokens | 60.6 ms | 20.8 ms | 2.9x |

The plan shrinks from 635 to 320 MiB. Against the FP32 Transformers model on
held-out WikiText-2 test passages with 15% of the tokens masked (1107, 1339
and 1508 masks at 64, 512 and 4096 tokens), the fp16 engine ranks the same
token first at 98.9% to 99.6% of the masks on B200 and B300, the mean KL is at
most 9e-5, the largest logit difference is 0.26, and the masked-token accuracy
stays within 0.2 point of FP32; no output was non-finite.

The fp16 premerge E2E case `yoso-4096-fp16` compares every returned logit with
Transformers on the E2E token IDs: largest absolute difference at most 0.5 and
cosine per masked row at least 0.9995 (measured at most 0.11 and at least
0.99998 on B200 and B300).

## FP8 quantization study (not shipped)

`--quantization fp8` is not offered: FP8 loses too much accuracy for its speed.
Measured with TensorRT 11.5.0.63 on top of the fp16 default, one sequence:
FP8 e4m3 weights with one scale per tensor (`amax / 448`, computed from the
checkpoint at build time), static per-tensor activation scales from max
calibration on 512 short and 32 full-length WikiText-2 train passages, fp16
Dequantize. Query, key and value (one shared input Quantize), `intermediate.dense`
and `output.dense` of the 12 layers were quantized; the attention output
projection, embeddings, attention and head stayed fp16. No calibrated scale was
an outlier (all within 20 times the median of its kind).

Engine GPU time per call (median; fp16 and FP8 engines built and timed
alternately in one process, two builds each):

| GPU | Profile | fp16 | FP8 | Speedup |
|---|---|---|---|---|
| B200 | 64 tokens (default) | 0.535 ms | 0.494 ms | 1.08x |
| B200 | 512 tokens | 1.137 ms | 1.022 ms | 1.11x |
| B300 | 64 tokens (default) | 0.570 ms | 0.592 ms | 0.96x |
| B300 | 512 tokens | 1.110 ms | 0.955 ms | 1.16x |

The plan shrinks from 320 to 245 MiB; the engine inspector shows 36 GEMMs with
FP8 inputs and FP8 weights (fused query/key/value, `intermediate.dense` and
`output.dense` of the 12 layers). Quality against the FP32 Transformers model
on held-out WikiText-2 test passages, 15% of the tokens masked (1107 masks at 64
tokens, 1185 at 512):

| GPU | Profile | Build | Same top token | Mean KL | Largest logit diff | Masked-token accuracy (FP32) |
|---|---|---|---|---|---|---|
| B200 | 64 | fp16 | 99.5% | 9e-5 | 0.12 | 33.0% (33.0%) |
| B200 | 64 | FP8 | 88.2% | 0.039 | 3.5 | 31.5% (33.0%) |
| B200 | 512 | FP8 | 92.7% | 0.027 | 4.3 | 52.9% (53.4%) |
| B300 | 64 | fp16 | 99.6% | 6e-5 | 0.16 | 33.0% (33.0%) |
| B300 | 64 | FP8 | 88.1% | 0.039 | 3.5 | 31.5% (33.0%) |
| B300 | 512 | FP8 | 91.5% | 0.026 | 3.7 | 53.4% (53.4%) |

No output was non-finite. The loss is spread over all projection kinds (B300,
64 tokens, one kind in FP8 at a time: query/key/value KL 0.0075, attention output
0.0066, `intermediate.dense` 0.019, `output.dense` 0.011), and no single kind
was faster than fp16 by itself. Adding the attention output projection gave
0.94x to 1.20x and a higher loss. NVFP4 was not tried, since FP8 already fails on
accuracy.
