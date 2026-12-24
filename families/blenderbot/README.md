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
compares elementwise; the fp16 case bounds the cosine similarity of every token
feature and the largest error relative to the largest reference value.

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
