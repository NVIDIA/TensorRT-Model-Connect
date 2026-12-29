# Jais 2 8B Chat

The TensorRT family serves `text_continuation` for
[inception42/Jais-2-8B-Chat](https://huggingface.co/inception42/Jais-2-8B-Chat).
It uses one GPU with BF16 weights and a fixed KV cache. Pass a text prefix
or token IDs to generate a greedy continuation. Text prefixes use the
checkpoint's ByteLevel BPE and BOS token. For chat, format the prefix using
the checkpoint's chat template before calling the task.

The decoder uses biased attention and MLP projections, affine LayerNorm,
full-width RoPE, and squared ReLU. It processes prefill in bounded chunks
and emits one vocabulary row per inference step.

The local E2E test uses the public text continuation SDK and compares
generated token IDs and decoded text with Transformers at the pinned revision.

## Precision

The build is BF16. The decoder projections (query, key, value, attention output, up and down)
are BF16 GEMMs on the checkpoint's BF16 weights, with FP32 accumulation in the kernel, one BF16
rounding of the product and the bias added in FP32. The language head stays an FP32 GEMM whose
result is rounded to BF16 once, as before. The norms, the squared ReLU, the attention scores
and the softmax run in FP32; the residual stream and the KV cache are BF16 and the logits are
FP32.

TensorRT 11.5, default 8,192-row cache, one decode step after 128, 1,024 and 3,000 cached
tokens, one 64-token prefill chunk and one request of 100 prompt tokens and 64 new tokens,
against the earlier build with FP32 projection GEMMs at optimization level 1:

| GPU | Build | Decode 128 | Decode 1,024 | Decode 3,000 | Prefill 64 | Request | Plan |
|---|---|---|---|---|---|---|---|
| B200 | FP32 GEMMs | 7.80 ms | 9.48 ms | 15.08 ms | 32.66 ms | 580 ms | 28,971 MiB |
| B200 | BF16 GEMMs | 4.39 ms (1.78x) | 6.17 ms (1.54x) | 11.86 ms (1.27x) | 4.58 ms (7.1x) | 308 ms (1.88x) | 15,452 MiB |
| B300 | FP32 GEMMs | 7.49 ms | 9.15 ms | 14.72 ms | 26.61 ms | 559 ms | 28,971 MiB |
| B300 | BF16 GEMMs | 4.44 ms (1.69x) | 6.21 ms (1.47x) | 11.68 ms (1.26x) | 4.57 ms (5.8x) | 318 ms (1.76x) | 15,452 MiB |

Teacher forced over 12,288 next-token positions (24 WikiText-2 test and 24 CNN/DailyMail
validation windows of 256 tokens) against the Transformers FP32 model, the BF16-GEMM engine has
KL 2.1e-3, top-1 agreement 97.3% and perplexity 30.61 (FP32 30.53; FP32-GEMM engine KL 2.0e-3,
top-1 97.6%; Transformers BF16 KL 2.1e-3, top-1 97.5% to 97.6%). No logit is non-finite.

## FP8

`quantization="fp8"` quantizes the original BF16 checkpoint while the engine is built (no FP8
checkpoint of Jais-2-8B-Chat exists). The query, key, value, attention output and up projections
of every decoder layer run as FP8 GEMMs: per-tensor weight scale `max(abs(weight)) / 448` and a
static per-tensor input scale from ModelOpt `FP8_DEFAULT_CFG` max calibration, stored in
`fp8_activation_scales.json`. The Dequantize layers and the GEMM output are BF16 and the bias is
added in FP32, as in the BF16 build. An input scale more than 20 times the median of its kind
stays BF16 (none in Jais-2-8B-Chat). The down projections stay BF16: their input is the squared
ReLU output, whose maximum per layer is 400 to 140,000; in FP8 they raise the KL divergence below
from 0.011 to 0.019 for 1.10x more decode speed. The embedding, the language head, the norms and
the attention stay as in the BF16 build. Other model configs need a new table from
`calibrate_fp8_scales.py`; the build refuses them until then.

TensorRT 11.5, same measurements as above:

| GPU | Build | Decode 128 | Decode 1,024 | Decode 3,000 | Prefill 64 | Request | Plan |
|---|---|---|---|---|---|---|---|
| B200 | BF16 | 4.34 ms | 6.09 ms | 11.81 ms | 4.55 ms | 304 ms | 15,452 MiB |
| B200 | FP8 | 3.77 ms (1.15x) | 5.80 ms (1.05x) | 11.88 ms (0.99x) | 3.95 ms (1.15x) | 273 ms (1.11x) | 11,404 MiB |
| B300 | BF16 | 4.32 ms | 6.05 ms | 11.62 ms | 4.77 ms | 310 ms | 15,452 MiB |
| B300 | FP8 | 3.73 ms (1.16x) | 5.68 ms (1.06x) | 11.65 ms (1.00x) | 3.90 ms (1.22x) | 280 ms (1.11x) | 11,404 MiB |

Over the same 12,288 positions against the Transformers FP32 model, the FP8 engine has KL
0.0110 to 0.0111, top-1 agreement 94.2% to 94.4% and perplexity 30.51 to 30.58 (FP32 30.53; BF16
engine KL 0.0021, top-1 97.3% to 97.6%). No logit is non-finite.
