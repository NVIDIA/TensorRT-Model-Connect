# Blenderbot

Install this family's build dependencies with
`python -m pip install -r families/blenderbot/requirements.txt`.

Native encoder token features for `facebook/blenderbot-400M-distill`.
The manifest pins the exact Hugging Face revision used by the E2E.

The task is `text_to_token_features`. The family owns scaled token embeddings,
learned positions starting at zero, two pre-normalized bidirectional encoder
blocks, exact erf GELU, and final encoder layer normalization. It returns each
supplied token's 1280-dimensional encoder feature. This slice does not run the
autoregressive decoder or generate conversational responses.

Supply pretokenized IDs. Every supplied ID is valid, including ID 0; no padding
is inferred. Output rows retain the original token IDs and sequence positions,
without byte offsets. Raw-text tokenization is not supported. The default
dynamic profile covers 1–64 tokens and can be increased through
`max_sequence_length` to the 128-position checkpoint limit. Batching and KV
caches are rejected.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/blenderbot/tests --e2e-model blenderbot -q
```

Set `TRTMC_BLENDERBOT_MODEL_DIR`, `TRTMC_BINARY`, and `TRTMC_RUNTIME_ROOT` to the
pinned checkpoint, native CLI, and DSO directory. The E2E compares every feature
with the independently loaded Transformers encoder for lengths 1, 5, 13, 32,
64, and 5, and checks token mapping and invalid requests. The FP32 case
compares elementwise; the fp16 and FP8 cases bound the cosine similarity of
every token feature and the largest error relative to the largest reference
value.

## Precision

The default build is fp16 (`--precision fp16`); `fp32` is also accepted. In
fp16 the projections, the attention and GELU run in fp16. The embeddings are
added, and the residual stream, the layer norms and the output features stay
float32, so the runtime is the same for both precisions.

TensorRT 11.5, one encoder call:

| Build | GPU | 1 token | 32 tokens | 64 tokens | Plan |
|---|---|---|---|---|---|
| fp32 | B200 | 340 us | 335 us | 395 us | 190 MiB |
| fp16 | B200 | 72 us (4.7x) | 68 us (4.9x) | 76 us (5.2x) | 95 MiB |
| fp32 | B300 | 335 us | 327 us | 381 us | 190 MiB |
| fp16 | B300 | 75 us (4.4x) | 71 us (4.6x) | 83 us (4.6x) | 96 MiB |

Quality against the FP32 Transformers model on 128 WikiText-2 test paragraphs
(64 encoder tokens each): the fp16 features feed the FP32 Transformers decoder,
teacher-forced on the next paragraph's first 32 tokens. fp16 has KL 7.7e-7
(B300) / 1.0e-6 (B200), top-1 agreement 99.9% and perplexity 107.39 against
107.39; the features of every paragraph have cosine similarity of at least
0.99999 to the FP32 features, and the greedy replies to 8 chat prompts are
identical. No output is non-finite.

## FP8 quantization

`--precision fp16 --quantization fp8` quantizes the original checkpoint while
the engine is built; no FP8 weights are stored. Recipe (encoder guideline,
ModelOpt and Edge-LLM public recipes): the query, key and value projections and
`fc1` / `fc2` of both encoder layers are W8A8 with FP8 e4m3 weights (one scale
per tensor, `amax / 448`, floor 2^-24) and static per-tensor input scales
(ModelOpt `FP8_DEFAULT_CFG` max calibration over 512 WikiText-2 training
paragraphs of at most 64 tokens, `calibrate_fp8_scales.py`, stored in
`fp8_activation_scales.json`). The attention output projection, the
embeddings, the norms and the attention matmuls are not quantized. The FP8
Dequantize layers are fp16.

TensorRT 11.5, one encoder call:

| Build | GPU | 1 token | 32 tokens | 64 tokens | Plan |
|---|---|---|---|---|---|
| fp16 | B200 | 72 us | 68 us | 76 us | 95 MiB |
| FP8 | B200 | 63 us (1.14x) | 59 us (1.15x) | 66 us (1.14x) | 61 MiB |
| fp16 | B300 | 74 us | 69 us | 81 us | 96 MiB |
| FP8 | B300 | 63 us (1.16x) | 63 us (1.09x) | 63 us (1.27x) | 61 MiB |

On the same 128 paragraphs FP8 has KL 7.1e-4 (B300) / 7.5e-4 (B200) against
the FP32 model, top-1 agreement 98.5% and perplexity 107.17 / 107.16 against
107.39; the features of every paragraph have cosine similarity of at least
0.9996 to the FP32 features, and 5 of 8 greedy chat replies are identical. No
output is non-finite. Quantizing the attention output projection too (output
up to about 1,200) gave KL 8.8e-4 and no speed.
