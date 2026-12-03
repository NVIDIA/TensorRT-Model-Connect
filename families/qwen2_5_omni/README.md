# Qwen2.5 Omni

Text continuation with the Thinker of
[Qwen/Qwen2.5-Omni-7B](https://huggingface.co/Qwen/Qwen2.5-Omni-7B): the
28-layer text decoder only (no audio, image or video input, no Talker or
speech output). `model.py` builds one TensorRT engine that takes one token per
step and keeps a fixed KV cache of `max_sequence_length` rows (2 to 1024,
default 128); the prompt is fed token by token through the same engine. The
runtime (`runtime/plugin.cpp`) tokenizes with the checkpoint's byte-level BPE
and decodes greedily. Batch 1 and one GPU are supported.

```bash
PYTHONPATH=core/builder:. python3 -m tensorrt_model_connect build \
  Qwen/Qwen2.5-Omni-7B --revision ae9e1690543ffd5c0221dc27f79834d0294cba00 \
  --task text_continuation --max-sequence-length 128 \
  --output qwen2.5-omni-7b-text.bundle
```

## Precision

The default is `--precision fp16`: FP16 weights, GEMMs, residual stream and KV
cache, with the RMSNorm statistics (the residual stream reaches about 1.1e4, so
its square overflows FP16), the rotary embedding, the softmax and the logits in
FP32. `--precision bf16` and `--precision fp32` (the old default, which
reproduces the Hugging Face FP32 greedy tokens exactly) also build. The E2E
manifests check the FP16 default (`qwen2.5-omni-7b-text`, the answer must start
with 6 tokens of the Hugging Face FP32 answer and contain the expected word;
measured: all 9 and 8 tokens equal) and FP32 (`qwen2.5-omni-7b-text-fp32`,
exact tokens).

Quality on the 5409 held-out tokens described below (`max_sequence_length`
1024, ranges B200 to B300; KL(reference || engine) per token). The BF16
checkpoint run in PyTorch BF16 is itself far from PyTorch FP32 on this model
(top-1 0.859), so both references are shown; FP16 stays at FP32 quality, BF16
does not:

| Engine | KL vs PyTorch BF16 | Top-1 vs BF16 | KL vs PyTorch FP32 | KL p99 vs FP32 | Top-1 vs FP32 |
| --- | --- | --- | --- | --- | --- |
| FP32 | 0.2643 | 0.859 | 0.00000 | 0.0000 | 1.000 |
| FP16 (default) | 0.2634 to 0.2639 | 0.860 | 0.00007 to 0.00045 | 0.0008 to 0.0056 | 0.992 to 0.996 |
| BF16 | 0.2294 | 0.851 | 0.0696 | 1.30 | 0.915 |

No logit was non-finite for FP16 or BF16 in these steps, in the 3 stress
sequences and in the 4 greedy prompts described below, at
`max_sequence_length` 1024 and 128. Speed with TensorRT 11.4, measured as
below (one decode step with logits to the host; the request is the 16-token
prompt and 64 new tokens):

| `max_sequence_length` | Engine | Plan | Step B200 / B300 | Request B200 / B300 |
| --- | --- | --- | --- | --- |
| 1024 | FP32 | 29054 MiB | 7.817 / 7.611 ms | 617.8 / 601.5 ms |
| 1024 | FP16 | 14529 to 14531 MiB | 4.416 / 3.777 ms (1.77x / 2.02x) | 349.1 / 298.6 ms |
| 1024 | BF16 | 14529 MiB | 3.953 / 3.859 ms (1.98x / 1.97x) | 312.5 / 305.0 ms |
| 128 | FP32 | 29053 MiB | 6.745 / 6.692 ms | 533.0 / 528.8 ms |
| 128 | FP16 | 14529 MiB | 4.080 / 3.509 ms (1.65x / 1.91x) | 322.6 / 277.4 ms |
| 128 | BF16 | 14528 MiB | 3.754 / 3.729 ms (1.80x / 1.79x) | 296.8 / 294.7 ms |

TensorRT 11.1 builds the FP16 engine too (B300, `max_sequence_length` 1024:
step 3.838 vs 7.589 ms for FP32, 1.98x; KL vs PyTorch FP32 0.00016; no
non-finite logit). FP16 is the default as it keeps FP32 quality on both GPUs;
BF16 is up to 1.12x faster than FP16 on B200 (cause not studied) and 1.02x to
1.06x slower on B300.

## Quantization

`--quantization fp8` builds the FP32 engine with FP8 decoder projections and
needs `--precision fp32`; the default stays unquantized (FP16). The FP8 numbers
below compare against the FP32 engine. Against the FP16 default (same jobs as
the table above) FP8 is 0.97x / 0.89x per step at `max_sequence_length` 1024
and 1.12x / 0.98x at 128 (B200 / B300), with KL 0.0078 to 0.0079 vs PyTorch
FP32 against 0.0004 or less for FP16. The same FP8 recipe on the FP16 build
gives non-finite logits on every step (FP16 Dequantize output); on the BF16
build it is finite and 1.39x / 1.28x faster than the FP16 default at 1024 but
has KL 0.084 vs PyTorch FP32.

```bash
PYTHONPATH=core/builder:. python3 -m tensorrt_model_connect build \
  Qwen/Qwen2.5-Omni-7B --revision ae9e1690543ffd5c0221dc27f79834d0294cba00 \
  --task text_continuation --precision fp32 --quantization fp8 \
  --max-sequence-length 128 --output qwen2.5-omni-7b-text-fp8.bundle
```

No FP8 or NVFP4 checkpoint of Qwen2.5-Omni-7B exists (the published quantized
ones are AWQ, GPTQ and GGUF), so `--quantization fp8` quantizes the original
checkpoint while it builds the engine (`quantization.py`); FP8 weights are
never stored. The recipe follows the VLM / omni guidelines of ModelOpt
(language model only, static per-tensor scales, max calibration):

| Part | Precision |
| --- | --- |
| q, k, v, o, gate, up and down projections of all 28 Thinker layers | FP8 W8A8: weight scale `amax / 448`, static input scale, FP32 Dequantize |
| q, k and v of one layer | One shared weight scale (the largest amax of the three): with a scale per projection the engine gives wrong logits on TensorRT 11.1 and 11.4 (KL 8.6, see below) |
| Down projection of layer 26 | FP32: its calibrated input scale is 56 times the median of its kind (the limit is 20 times) |
| Token embedding, head, norms, attention core, KV cache | FP32 as in the unquantized build |

The input scales (`fp8_activation_scales.json`) are `amax / 448` from ModelOpt
`FP8_DEFAULT_CFG` on the BF16 Thinker in PyTorch, over 512 cnn_dailymail
training articles with their highlights in the chat format (448 of up to 512
tokens and 64 of up to 1024 tokens). Rerun `calibrate_scales.py` for another
checkpoint: an entry is keyed by the decoder config and also stores the first 8
values of the final norm weight, so another checkpoint of the same config is
refused, as are a checkpoint that is already quantized and any format but
`fp8`. The attention is explicit (FP32 scores), so the attention output
projection is quantized as well. FP8 builds turn the fused gate/up (dual GEMM)
kernel off, as the other FP8 families do.

Measured with TensorRT 11.4, batch 1, the engine driven like the runtime (one
token per step, present K/V copied to the cache, logits copied to the host and
the argmax taken there; all variants of a GPU built and timed in one job,
medians of 7 interleaved rounds). A request is the 16-token chat prompt
"What is 2 + 2?" and 64 new tokens (79 steps):

| `max_sequence_length` | Engine | Plan | Step B200 / B300 | Request B200 / B300 |
| --- | --- | --- | --- | --- |
| 1024 | FP32 | 29054 MiB | 7.862 / 7.635 ms | 621.3 / 603.1 ms |
| 1024 | FP8 | 10588 MiB (-64%) | 4.525 / 4.303 ms (1.74x / 1.77x) | 357.5 / 340.0 ms (1.74x / 1.77x) |
| 128 | FP32 | 29053 MiB | 6.754 / 6.695 ms | 533.7 / 528.9 ms |
| 128 | FP8 | 10588 MiB | 3.655 / 3.570 ms (1.85x / 1.88x) | 288.9 / 282.2 ms (1.85x / 1.87x) |

The bundle (`max_sequence_length` 128) shrinks from 30.5 GB to 11.1 GB (-64%).
TensorRT 11.1 builds the FP8 engine too (B300, `max_sequence_length` 1024: step
1.77x, KL vs FP32 0.0070 on 3069 tokens, no non-finite value). A control that
only stores the same projections as BF16 (BF16 GEMM, the rest FP32) is 1.52x to
1.58x faster than FP32, so FP8 is 1.14x to 1.19x faster than that.

Quality on 5409 held-out teacher-forced tokens (4 windows of 1024 tokens of
WikiText-2 test and 2 cnn_dailymail test articles in the chat format, none used
for calibration), engine with `max_sequence_length` 1024. KL is
KL(reference || engine) per token. The original BF16 model in transformers
(eager attention) is itself far from the FP32 one on this model (KL(FP32 ||
BF16) 0.188, top-1 0.859), and the FP32 engine matches transformers FP32
exactly, so both references are shown. Ranges are B200 to B300:

| Engine | KL vs BF16 | Top-1 vs BF16 | KL vs FP32 | KL p99 vs FP32 | Top-1 vs FP32 |
| --- | --- | --- | --- | --- | --- |
| FP32 (default) | 0.2643 | 0.859 | 0.00000 | 0.0000 | 1.000 |
| FP8 (shipped) | 0.2688 to 0.2691 | 0.852 | 0.0078 to 0.0079 | 0.058 | 0.951 |
| FP8, separate q/k/v weight scales | 8.6 | 0.003 | 8.8 | 15.9 | 0.003 |

A PyTorch fake-quant simulation of the same FP8 recipe on the FP32 model gives
KL 0.0074 vs FP32 (top-1 0.962), so the engine matches the expected FP8 loss.
No logit was non-finite in the 5409 steps, in 3 stress sequences of 1024
tokens (random ids, one repeated token, repeated text) and in greedy decoding
of 4 prompts (one up to the full 1024-row cache). FP8 greedy answers to the
two premerge prompts equal the FP32 ones ("2 + 2 equals 4.", "The capital of
France is Paris.").

NVFP4 was measured and is not shipped: it needs a KL of at most about twice
that of FP8, and the best layout is 4.7 times (against FP32; 5 times the
FP8 loss against BF16). It is only 1.01x to 1.06x faster than FP8 per step (1.07x to 1.10x at
`max_sequence_length` 128 on B200),
since the FP32 head (2.2 GB) and the FP32 attention stay. NVFP4 uses
`add_dynamic_quantize`, per-16 E4M3 block scales, `weight_scale_2 = amax / (6 * 448)`
and the FP8 input scale over 6 (`max_sequence_length` 1024, ranges B200 to B300):

| NVFP4 layout | Plan | Step vs FP8, B200 / B300 | KL vs FP32 | Top-1 vs FP32 | KL vs BF16 |
| --- | --- | --- | --- | --- | --- |
| All seven projections NVFP4 | 7888 MiB | 1.06x / 1.01x | 0.0753 | 0.862 to 0.864 | 0.313 to 0.314 |
| Gate, up, down NVFP4; q, k, v, o FP8 | 8235 MiB | 1.04x / 1.03x | 0.0587 to 0.0591 | 0.878 | 0.304 to 0.306 |
| As the second, layers 0, 1, 26, 27 MLP in FP8 | 8547 MiB | 1.01x / 1.02x | 0.041 to 0.045 | 0.900 to 0.901 | 0.284 to 0.290 |
| Gate, up NVFP4; the rest as in FP8 | 8999 MiB | 1.05x / 1.03x | 0.0368 to 0.0375 | 0.902 to 0.907 | 0.287 to 0.289 |

`tests/test_quantization.py` covers the FP8 recipe, the scale file, the shared
q/k/v weight scale, the rejected requests and a tiny FP32 / FP8 engine; the
`qwen2.5-omni-7b-text-fp8` manifest runs the FP8 bundle through the native
runtime.
