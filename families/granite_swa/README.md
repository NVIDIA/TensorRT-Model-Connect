# Granite SWA token features

This family implements `ibm-granite/granite-swash-2b` at revision
`af1e3227100b61088eead48389ab5409b5d0e39c` as `text_to_token_features`
on one GPU, in bf16 (the default) or FP32. Supply pretokenized IDs; the output
contains all final 2560-dimensional backbone rows. All supplied tokens
participate in attention, including padding ID 100256.

The graph includes all 24 layers and their declared full/sliding causal
attention order, grouped KV, default rotary positions, learned attention sinks,
RMSNorm, and SwiGLU.
It preserves the checkpoint's embedding multiplier 12, residual multiplier
0.28, and attention multiplier `1/128`. Sliding layers retain 128 causal keys.
The default sequence profile is 1–192 tokens, configurable up to 8192.

The FP32 manifest qualifies lengths 1, 5, 128, 129, and 192, padding IDs as real
tokens, repeated requests, and invalid inputs against the independent
Transformers 5.16.1 FP32 eager backbone at `atol=0.001`, `rtol=0.0001`.
The bf16 manifest runs the same requests and a 111-token English paragraph; it
bounds the cosine of every feature row and, on the paragraph, the mean KL
divergence and top-1 agreement of the next-token distributions of the tied
output head against the FP32 backbone.
Raw text, the vocabulary head, KV caching, generation, MoE checkpoints,
and per-layer NoPE/rotary variants are outside this Task slice.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/granite_swa/tests --e2e-model granite_swa -q
```

Install `families/granite_swa/requirements.txt` in an isolated family environment.
Set `TRTMC_GRANITE_SWA_MODEL_DIR` to the pinned checkpoint,
`TRTMC_BINARY` to `trtmc`, and `TRTMC_RUNTIME_ROOT` to the directory containing
the backend and `libtrtmc_model_granite_swa.so`. Without a model directory,
the pinned checkpoint must be locally cached.

Set `TRTMC_NATIVE_BUILD_DIR` to the CMake build with tests enabled. The E2E
runner compares several requests on one loaded Task instance.

## Precision

The checkpoint is stored in bf16, and bf16 is the default. The bf16 engine keeps
the residual stream, the RMS-norm statistics, the rotary products, the attention
scores, Softmax and sink terms, and the output in FP32; the projections, the
embedding table and the attention products run in bf16. The FP32 build matches
the FP32 Transformers backbone within the tolerances above.

TensorRT 11.5, default 192-token profile, GPU time of one request, bf16 against
FP32:

| GPU | 32 tokens | 192 tokens | Plan |
|---|---|---|---|
| B200 | 2.09 / 5.79 ms (2.8x) | 4.19 / 23.27 ms (5.6x) | 4.0 / 8.0 GiB |
| B300 | 1.89 / 5.91 ms (3.1x) | 3.78 / 22.02 ms (5.8x) | 4.0 / 8.0 GiB |

On 64 held-out windows of at most 192 tokens (40 from the WikiText-2 test split,
24 cnn_dailymail test articles; 12,129 predicted tokens), the tied output head
applied to the bf16 features has a mean KL divergence of 1.2e-4 against the FP32
Transformers model, 99.5% top-1 agreement and perplexity 17.69 (FP32 17.69); the
lowest feature-row cosine is 0.9986 and no value is non-finite.
