# DiffLlama token features

This family implements `kajuma/DiffLlama-0.3B-handcut` at revision
`c2ad1209f1c1ebd4d4ab2eaf5c8002b541b87140` as `text_to_token_features`
on one GPU, in fp16 by default (`--precision fp32` is also supported; the
norms keep float32 statistics). It accepts pretokenized IDs and returns all
final 2048-dimensional hidden states as float32. Every supplied position
participates in causal attention; no padding mask is inferred from IDs.

The graph includes all 16 checkpoint layers, grouped KV projection,
Llama-3 frequency scaling, paired value heads, learned differential
coefficients, per-pair RMS normalization without affine parameters,
pre-attention and pre-MLP RMSNorm, SwiGLU, and final RMSNorm.
The default sequence profile is 1–64 tokens, bounded by the checkpoint's
configured position limit when changed explicitly.

The pinned manifests qualify lengths 1, 5, 13, 32, and 64 and repeated
requests against the independent Transformers FP32 eager reference: the fp32
build at `atol=0.001`, `rtol=0.0001`; the fp16 build by the per-position
relative L2 error of the features and the KL divergence of the next-token
distributions through the tied embedding (see `tests/test_e2e.py`), and the
FP8 build the same way with wider bounds.
Invalid IDs, empty or oversized sequences, and raw text are rejected. The
vocabulary projection, KV caching, and autoregressive generation are outside
this Task slice.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/diffllama/tests --e2e-model diffllama -q
```

Set `TRTMC_DIFFLLAMA_MODEL_DIR` to the pinned checkpoint,
`TRTMC_BINARY` to `trtmc`, and `TRTMC_RUNTIME_ROOT` to the directory containing
the backend and `libtrtmc_model_diffllama.so`. Without a model directory,
the test requires the pinned snapshot in the local Hugging Face cache.

## Precision

Latency of one 64-token request (median, TensorRT 11.5) and plan size:

| Build | B200 | B300 | Plan |
|---|---|---|---|
| fp32 | 4.90 ms | 4.73 ms | 4717 MiB |
| fp16 (default) | 1.37 ms (3.6x) | 1.25 ms (3.8x) | 2361 MiB |

On 128 windows of 64 tokens of the WikiText-2 `test` split, the fp16 features
through the tied embedding give a mean KL of 1e-6 to 1.1e-5 against the
Transformers FP32 next-token distributions and 99.5 to 99.8 % top-1 agreement;
no output is non-finite.

## Quantization

`--quantization fp8` quantizes the original checkpoint at build time; FP8
weights are never stored. The query, key, value and output projections and the
gate, up and down projections of all 16 layers (112 projections) get
per-tensor FP8 weights (amax / 448, floor 2^-24) and static activation scales
from `fp8_activation_scales.json`, calibrated with ModelOpt `FP8_DEFAULT_CFG`
(max) on 512 windows of 64 tokens of the WikiText-2 `train` split
(`calibrate_fp8_scales.py`); no projection is an outlier. The token embedding,
the norms, the differential attention and the final norm are not quantized.
The plan runs 64 FP8 GEMM kernels: per layer one fused query/key/value GEMM,
the output projection, one fused gate/up GEMM and the down projection.

| Build | B200 | B300 | Plan |
|---|---|---|---|
| fp16 | 1.37 ms | 1.25 ms | 2361 MiB |
| fp16 + FP8 | 1.10 ms (1.25x) | 1.00 ms (1.25x) | 1434 MiB |

On the same WikiText-2 `test` windows, the FP8 build gives a mean KL of 0.0029
against the Transformers FP32 next-token distributions and 92.5 to 92.7 % top-1
agreement (fp16: 99.5 to 99.8 %). The checkpoint's own perplexity on this text
is about 10270 (fp32, fp16 and FP8 alike), so its next-token distributions are
nearly flat and close candidates swap easily; KL is the better measure here.
Keeping the attention output projections (KL 0.0024), all attention
projections (0.0015) or the down projections (0.0023) in fp16 adds 2 to 7 %
latency (B200) for a small KL gain.
