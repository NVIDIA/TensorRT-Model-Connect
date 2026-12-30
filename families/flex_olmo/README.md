# FlexOlmo

The `flex_olmo` family implements raw, greedy `text_continuation` for
[allenai/FlexOlmo-7x7B-1T](https://huggingface.co/allenai/FlexOlmo-7x7B-1T).
It uses a single GPU and supports batch size one, all-expert routing, equal
query and KV head counts, and unscaled rotary positions. The native Task
accepts plain text and token ID prefixes.

The bundle contains one strongly typed TensorRT engine per decoder block and
one output projection engine. All engines are resident for inference. Token
embedding lookup is on the host, while the decoder cache and all transformer
and output projection operations are on the GPU.

## Precision

The default precision is `bf16`; `precision="fp32"` builds the checkpoint's
FP32 weights as before.

| Part | `bf16` (default) | `fp32` |
|---|---|---|
| q, k, v and output projections, the gate, up and down projections of all seven experts, `lm_head` | bf16 weights and GEMMs (FP32 result) | fp32 |
| Router, norms, RoPE, attention scores, residual stream, expert mix | fp32 | fp32 |
| KV cache, engine inputs and outputs, host embedding table | fp32 | fp32 |

The checkpoint is stored in FP32; bf16 weights are rounded to nearest even
when the engines are built. The native runtime is the same for both
precisions. Every expert runs on every token, so a decode step reads all
33 B projection weights: halving their bytes halves the step.

Results: TensorRT 11.5, `max_sequence_length` 256, batch 1. Decode is one
step (every block engine and the head, logits to the host) at cache row 64 to
112, driven like the native runtime, median of 3 rounds of 48 steps. Quality
is teacher-forced over 4064 held-out tokens (16 WikiText-2 test windows and
16 cnn_dailymail test articles, 128 tokens each) against Transformers 5.2.0
FP32: KL(reference || engine) per token, top-1 agreement and perplexity.

| GPU | Decode fp32 | Decode bf16 | Plans fp32 / bf16 |
|---|---|---|---|
| B200 | 25.1 ms | 13.9 ms (1.81x) | 122.4 / 61.2 GiB |
| B300 | 24.5 ms | 13.3 ms (1.84x) | 122.4 / 61.2 GiB |

| Engine | KL mean / p99 | Top-1 | Perplexity |
|---|---|---|---|
| fp32 | 3e-11 / 3e-10 | 100% | 21.786 |
| bf16 (default) | 0.00011 / 0.00073 | 99.1% | 21.787 |

Quality is from B200; B300 bf16 gives KL 0.00012 (p99 0.00079), top-1 98.9%.

- Transformers BF16 against FP32 on the same tokens: KL 0.00057 (p99 0.0040),
  top-1 98.6%; Transformers FP32 perplexity 21.79.
- NaN scan: no non-finite logit in the held-out runs or in a 256-step run
  (random tokens, then greedy to the end of the cache).

## Quantization

`quantization="fp8"` (with `precision="bf16"`) builds FP8 W8A8 engines from the
FP32 checkpoint. The default stays `quantization="none"`. No ModelOpt FP8 or
NVFP4 checkpoint of FlexOlmo-7x7B-1T is published, so the weights are quantized
while the engines are built; FP8 weights are not stored.

| Part | FP8 build |
|---|---|
| q, k, v and output projections, gate, up and down projections of all seven experts (all 32 layers) | FP8 weights (per-tensor scale `amax / 448`) and FP8 inputs (static per-tensor scale), bf16 GEMM output, FP32 after the GEMM |
| Router, `lm_head`, norms, RoPE, attention, residual stream, KV cache, embedding table | same as bf16 |

Activation scales are in `fp8_activation_scales.json` (320 scales: q/k/v share
one input scale, the gate and up projections of all experts share one). They
were calibrated once with `calibrate_scales.py` (max calibration, 192 texts,
94003 tokens: 96 WikiText-2 train and 96 cnn_dailymail train texts, up to 512
tokens each) on the Transformers FP32 model. The file is keyed by the model
config and the final norm weights; a different checkpoint is refused. A
checkpoint that already carries a `quantization_config` is refused too.

Results: same setup as above (TensorRT 11.5, `max_sequence_length` 256, 4064
held-out tokens, which are not in the calibration set).

| Engine | Decode B200 | Decode B300 | Plans | KL mean / p99 | Top-1 | Perplexity |
|---|---|---|---|---|---|---|
| bf16 (default) | 13.9 ms | 13.3 ms | 61.2 GiB | 0.00011 / 0.00073 | 99.1% | 21.787 |
| FP8 | 8.3 ms (1.67x) | 8.4 ms (1.59x) | 31.1 GiB | 0.015 / 0.11 | 94.6% | 21.809 |
| NVFP4 experts, FP8 attention (not shipped) | 7.6 ms | 7.4 ms | 18.7 GiB | 0.065 / 0.79 | 87.7% | 22.306 |
| NVFP4 all projections (not shipped) | 7.4 ms | 7.4 ms | 17.8 GiB | 0.084 / 0.92 | 86.2% | 22.765 |

NVFP4 (block 16, FP8 block scales, dynamic activation quantization) is not
shipped: it is only 1.10x faster than FP8 while its KL is 4.2x (experts only)
or 5.5x (all projections) the FP8 KL. FP8 gives no non-finite logit in the
held-out runs or the 256-step NaN scan on either GPU.

## Tests

`tests/manifests/flex-olmo-7x7b-1t.json` (fp32) exercises the native Task and
CLI against the Transformers FP32 eager reference using exact continuation
token IDs. `tests/manifests/flex-olmo-7x7b-1t-bf16.json` (bf16, premerge) is
teacher-forced: the bundle's block engines are fed the FP32 Transformers
greedy tokens of 7 prompts (48 tokens each) and must pick the FP32 token on at
least 95% of the steps with a mean KL(FP32 || engine) of at most 0.005; the
native runtime must pick the engine's token while its greedy text follows
FP32. `tests/manifests/flex-olmo-7x7b-1t-fp8.json` (FP8, premerge) is the same
check with at least 93% top-1 and a mean KL of at most 0.02; it fails when the
activation scales are multiplied by 0.1 or 0.3.
