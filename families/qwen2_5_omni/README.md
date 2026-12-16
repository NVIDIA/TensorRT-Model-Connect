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

`--quantization fp8` builds the FP16 engine (the default precision) with FP8
decoder projections; the default stays unquantized. `--precision fp32
--quantization fp8` also builds (the FP32 engine with the same FP8
projections, the first FP8 build of this family); `--precision bf16` is refused
with FP8, as the BF16 engine alone has KL 0.070 vs PyTorch FP32, 9 times the
FP8 loss.

```bash
PYTHONPATH=core/builder:. python3 -m tensorrt_model_connect build \
  Qwen/Qwen2.5-Omni-7B --revision ae9e1690543ffd5c0221dc27f79834d0294cba00 \
  --task text_continuation --quantization fp8 \
  --max-sequence-length 128 --output qwen2.5-omni-7b-text-fp8.bundle
```

Speed against the FP16 default with TensorRT 11.4 (all engines of a GPU built
and timed in one job, medians of 7 interleaved rounds; driven as described
below). Prefill is the 16-token prompt fed token by token; the request adds
64 new tokens:

| `max_sequence_length` | Engine | Plan | Decode step B200 / B300 | Prefill B200 / B300 | Request B200 / B300 |
| --- | --- | --- | --- | --- | --- |
| 1024 | FP16 (default) | 14531 MiB | 4.407 / 3.790 ms | 70.7 / 60.8 ms | 348.3 / 299.6 ms |
| 1024 | FP8, FP16 engine | 8381 MiB (-42%) | 3.247 / 2.988 ms (1.36x / 1.27x) | 52.1 / 47.9 ms | 256.7 / 236.2 ms (1.36x / 1.27x) |
| 1024 | FP8, FP32 engine | 10588 MiB | 4.584 / 4.367 ms (0.96x / 0.87x) | 73.5 / 70.2 ms | 362.3 / 345.6 ms |
| 128 | FP16 (default) | 14530 MiB | 4.142 / 3.623 ms | 66.5 / 58.1 ms | 327.4 / 286.4 ms |
| 128 | FP8, FP16 engine | 8379 MiB | 3.023 / 2.830 ms (1.37x / 1.28x) | 48.5 / 45.4 ms | 239.0 / 223.7 ms (1.37x / 1.28x) |
| 128 | FP8, FP32 engine | 10588 MiB | 3.615 / 3.567 ms (1.15x / 1.02x) | 58.0 / 57.2 ms | 285.8 / 281.9 ms |

TensorRT 11.1 builds the FP16 FP8 engine too (B300, `max_sequence_length`
1024: step 3.197 vs 3.817 ms for FP16, 1.19x; KL vs PyTorch FP32 0.0079; no
non-finite value).

In the FP16 engine each FP8 projection dequantizes to FP32, multiplies in FP32
and casts the output to FP16. With FP16 Dequantize outputs, TensorRT 11.4
picks FP8 GEMM kernels that accumulate or write in FP16 and every logit is
non-finite (the first bad output is the attention output projection of layer
0). FP32 Dequantize on only the down or only the attention output projections,
or no FP8 on the attention projections, still gives non-finite logits on B200.
With FP32 Dequantize outputs the FP8 GEMMs accumulate in FP32 and only their
output is cast to FP16.

No FP8 or NVFP4 checkpoint of Qwen2.5-Omni-7B exists (the published quantized
ones are AWQ, GPTQ and GGUF), so `--quantization fp8` quantizes the original
checkpoint while it builds the engine (`quantization.py`); FP8 weights are
never stored. The recipe follows the VLM / omni guidelines of ModelOpt
(language model only, static per-tensor scales, max calibration):

| Part | Precision |
| --- | --- |
| q, k, v, o, gate, up and down projections of all 28 Thinker layers | FP8 W8A8: weight scale `amax / 448`, static input scale, FP32 Dequantize and accumulation, output in the build precision |
| q, k and v of one layer | One shared weight scale (the largest amax of the three): with a scale per projection the engine gives wrong logits on TensorRT 11.1 and 11.4 (KL 8.6, see below) |
| Down projection of layer 26 | Build precision (FP16 by default): its calibrated input scale is 56 times the median of its kind (the limit is 20 times) |
| Token embedding, head, norms, attention core, KV cache | As in the unquantized build of the same precision |

The input scales (`fp8_activation_scales.json`) are `amax / 448` from ModelOpt
`FP8_DEFAULT_CFG` on the BF16 Thinker in PyTorch, over 512 cnn_dailymail
training articles with their highlights in the chat format (448 of up to 512
tokens and 64 of up to 1024 tokens). Rerun `calibrate_scales.py` for another
checkpoint: an entry is keyed by the decoder config and also stores the first 8
values of the final norm weight, so another checkpoint of the same config is
refused, as are a checkpoint that is already quantized and any format but
`fp8`. The attention is explicit (FP32 softmax), so the attention output
projection is quantized as well. FP8 builds turn the fused gate/up (dual GEMM)
kernel off, as the other FP8 families do.

Speed is measured with batch 1, the engine driven like the runtime (one token
per step, present K/V copied to the cache, logits copied to the host and the
argmax taken there). Against the FP32 engine, the FP8 FP32 engine is 1.74x to
1.88x faster per step and its bundle (`max_sequence_length` 128) is 11.1 GB
instead of 30.5 GB; the FP8 FP16 bundle is 8.8 GB.

Quality on 5409 held-out teacher-forced tokens (4 windows of 1024 tokens of
WikiText-2 test and 2 cnn_dailymail test articles in the chat format, none used
for calibration), engine with `max_sequence_length` 1024. KL is
KL(reference || engine) per token. The original BF16 model in transformers
(eager attention) is itself far from the FP32 one on this model (KL(FP32 ||
BF16) 0.188, top-1 0.859), and the FP32 engine matches transformers FP32
exactly, so both references are shown. Ranges are B200 to B300:

| Engine | KL vs BF16 | Top-1 vs BF16 | KL vs FP32 | KL p99 vs FP32 | Top-1 vs FP32 |
| --- | --- | --- | --- | --- | --- |
| FP32 | 0.2643 | 0.859 | 0.00000 | 0.0000 | 1.000 |
| FP16 (default) | 0.2634 to 0.2635 | 0.860 to 0.861 | 0.00015 to 0.00045 | 0.002 to 0.006 | 0.992 to 0.995 |
| FP8, FP16 engine | 0.2674 to 0.2675 | 0.850 to 0.852 | 0.0079 | 0.068 to 0.071 | 0.949 to 0.950 |
| FP8, FP32 engine | 0.2688 to 0.2691 | 0.852 | 0.0078 to 0.0079 | 0.058 | 0.951 |
| FP8, FP32 engine, separate q/k/v weight scales | 8.6 | 0.003 | 8.8 | 15.9 | 0.003 |

A PyTorch fake-quant simulation of the same FP8 recipe on the FP32 model gives
KL 0.0074 vs FP32 (top-1 0.962), so the engine matches the expected FP8 loss.
No FP8 logit was non-finite (FP16 or FP32 engine) in the 5409 steps, in 3
stress sequences of 1024 tokens (random ids, one repeated token, repeated
text) and in greedy decoding of 4 prompts (one up to the full 1024-row cache),
nor at `max_sequence_length` 128. In the `qwen2.5-omni-7b-text-fp8` E2E case
(FP16 engine, B200 and B300, 4 builds each) 8 or 9 of the 9 tokens of the
first answer and all 8 of the second equal the Hugging Face FP32 ones (the
manifest needs 6); with 8, the first answer goes on after "2 + 2 equals 4."
where the reference ends. The case also feeds the prompt and the reference
answer through the engine one token per step (45 steps) and needs a mean KL vs
PyTorch FP32 of at most 0.03 (measured 0.0058 to 0.0077). With every input
scale times 0.1 or 0.3 the case fails (KL 5.65 to 5.72 and 1.79 to 1.80; at
0.3 the greedy answers are still equal, so only the KL catches it); times 3 it
passes (KL 0.0032: a larger scale only loses resolution near zero). The FP32
engine answers equal the FP32 ones (`qwen2.5-omni-7b-text-fp8-fp32`).

NVFP4 is not shipped. It needs a KL of at most about twice that of FP8 and at
least 0.8x the FP8 speed on B200 and B300; on the FP16 engine the best layout
has 5.0 times the FP8 KL. NVFP4 uses `add_dynamic_quantize`, per-16
E4M3 block scales, `weight_scale_2 = amax / (6 * 448)` (one amax for q, k and
v) and the FP8 input scale over 6; the other projections use the FP8 recipe
above. As for FP8, the NVFP4 Dequantize layers output FP32 and the output is
cast to FP16; every NVFP4 GEMM is a block-scaled E2M1 kernel with FP32
accumulation. FP16 engine, TensorRT 11.4, `max_sequence_length` 1024, ranges
B200 to B300 (KL against PyTorch FP32; FP8 has 0.0078 to 0.0079):

| NVFP4 layout | Plan | Step vs FP8, B200 / B300 | KL vs FP32 | KL vs FP8 | Top-1 vs FP32 | KL vs BF16 |
| --- | --- | --- | --- | --- | --- | --- |
| All seven projections NVFP4 | 5681 to 5684 MiB | 0.91x / 0.90x | 0.0749 | 9.5x | 0.867 to 0.869 | 0.313 to 0.314 |
| Gate, up, down NVFP4; q, k, v, o FP8 | 6026 to 6028 MiB | 0.95x / 0.92x | 0.0572 to 0.0575 | 7.3x | 0.881 to 0.883 | 0.305 to 0.306 |
| As the second, layers 0, 1, 26, 27 MLP in FP8 | 6338 to 6341 MiB | 0.95x / 0.93x | 0.0426 to 0.0430 | 5.4x | 0.900 | 0.286 to 0.290 |
| Gate, up NVFP4; the rest as in FP8 | 6791 MiB | 1.08x / 1.10x | 0.0390 | 5.0x | 0.903 | 0.289 |

At `max_sequence_length` 128 the step is 0.91x to 1.11x that of FP8 (gate and
up only: 1.11x / 1.10x). With FP16 NVFP4 Dequantize outputs (FP32 accumulation,
FP16 output) the step is 1.00x to 1.06x that of FP8 with the same KL. TensorRT
11.1 (B300) gives the same picture: KL 0.0376 to 0.0733, 0.95x to 1.07x the
FP8 step. No NVFP4 logit was non-finite in the checks described above. On the
FP32 engine NVFP4 was 1.01x to 1.10x faster than FP8 with the same KL ratio
(4.7 times at best).

`tests/test_quantization.py` covers the FP8 recipe, the scale file, the shared
q/k/v weight scale, the FP32 Dequantize of an FP8 projection, the rejected
requests and tiny FP16 / FP32 FP8 engines; the `qwen2.5-omni-7b-text-fp8`
manifest runs the FP8 bundle through the native runtime.
