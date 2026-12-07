# SeamlessM4T v2

Text-to-text translation with
[facebook/seamless-m4t-v2-large](https://huggingface.co/facebook/seamless-m4t-v2-large):
the 24-layer text encoder and the 24-layer multilingual text decoder only (no
speech encoder, speech generation or vocoder). `model.py` builds two TensorRT
engines, FP16 by default: the encoder runs once per request, and the decoder
recomputes all `max_sequence_length` rows (3 to 4096, default 128) at every
step (no KV cache) and returns the logits of the last row. The runtime
(`runtime/plugin.cpp`) tokenizes with the checkpoint's BPE, adds the source
language token, and decodes greedily after the target language token.
`precision` is `fp16` (default) or `fp32`; batch 1 and one GPU only. The FP16
and FP32 bundles reproduce the Hugging Face FP32 greedy tokens of the premerge
inputs exactly (`tests/test_e2e.py`).

```bash
PYTHONPATH=core/builder:. python3 -m tensorrt_model_connect build \
  facebook/seamless-m4t-v2-large --revision 5f8cc790b19fc3f67a61c105133b20b34e3dcb76 \
  --task text_translation --max-sequence-length 128 \
  --output seamless-m4t-v2-large-text.bundle
```

Add `--precision fp32` for the FP32 build.

## Precision

The FP16 build uses FP16 weights and activations (attention scores, softmax,
GEMMs, residual stream); the layer norm statistics run in FP32, the attention
mask value is -30000 instead of -1e9, and the engine inputs and outputs stay
FP32, so the runtime is the same for both builds. The FP32 networks are
unchanged. No layer needs FP32: the largest activation of the FP32 model on
the held-out and stress inputs below is 38324 (the encoder residual stream),
below the FP16 limit of 65504, and no FP16 engine output was non-finite.

Measured with TensorRT 11.4, batch 1, the engines driven like the runtime
(source encoded once, decoder inputs copied in and logits copied to the host
every step, argmax on the host; all builds of a GPU in one job, medians of 7
interleaved rounds). The request is the first premerge input (English to
French) with 64 decoder steps; the real translation stops after 16:

| Build | Plans B200 / B300 | Encoder B200 / B300 | Decoder step B200 / B300 | Request (64 steps) B200 / B300 | Request (16 steps, to EOS) B200 / B300 |
| --- | --- | --- | --- | --- | --- |
| FP32 | 6233 MiB | 5.39 / 5.18 ms | 7.34 / 7.02 ms | 482.6 / 462.3 ms | 124.7 / 119.5 ms |
| FP16 (default) | 3121 / 3621 MiB | 0.90 / 0.84 ms | 1.33 / 1.24 ms | 93.2 / 87.5 ms (5.18x / 5.29x) | 24.0 / 22.5 ms (5.19x / 5.30x) |

TensorRT 11.1 (B300): FP16 request 87.1 vs 463.7 ms (5.32x), same quality.

Quality on 224 held-out WMT14 and WMT16 test sentences (16 per direction, 14
directions: cs, de, fi, fr, ro, ru, tr to and from English). KL is
KL(PyTorch FP32 || engine) per token on the 6302 tokens of the PyTorch FP32
greedy translations, teacher-forced; the original checkpoint is FP32, so
PyTorch FP32 (eager attention, no TF32) is the reference. BLEU and chrF are
against the WMT references (sacrebleu):

| Engine | KL mean | KL p99 | Top-1 | Same greedy translation as PyTorch FP32 | BLEU | chrF |
| --- | --- | --- | --- | --- | --- | --- |
| PyTorch FP32 | 0 | 0 | 1.000 | 100% | 32.83 | 58.28 |
| PyTorch BF16 | 0.00013 | 0.0008 | 0.998 | 92.4% | 32.56 | 58.11 |
| FP32 engine | 0.00000 | 0.00000 | 1.000 | 100% | 32.83 | 58.28 |
| FP16 engine (default), B200 / B300 | 0.000006 / 0.000027 | 0.00004 / 0.00014 | 0.999 | 98.2% / 96.0% | 32.77 / 32.80 | 58.31 / 58.24 |

No logit or encoder output was non-finite in the teacher-forced steps, the
greedy translations, or 42 stress requests decoded for the full 126 steps
(random token ids, one repeated token and 125 tokens of repeated text, each to
14 target languages: French, German, Chinese, Russian, Japanese, Arabic,
Hindi, Spanish, Korean, Turkish, Vietnamese, Portuguese, Czech, Finnish).

The decoder has no KV cache, but a cache would gain little: a decoder with 8
rows instead of 128 takes 1.25 / 1.18 ms per step in FP16 (B200 / B300),
only 6% less than the 128-row step, so the step is bound by the weights it
reads (about 1.7 GB in FP16, the 256102 x 1024 head alone 0.5 GB) and by the
number of kernels, not by the rows.

## Quantization

`--quantization fp8` builds the FP32 engines with FP8 projections; it needs
`--precision fp32` (an FP8 request with `fp16` is refused). The default stays
unquantized.

```bash
PYTHONPATH=core/builder:. python3 -m tensorrt_model_connect build \
  facebook/seamless-m4t-v2-large --revision 5f8cc790b19fc3f67a61c105133b20b34e3dcb76 \
  --task text_translation --precision fp32 --quantization fp8 \
  --max-sequence-length 128 --output seamless-m4t-v2-large-text-fp8.bundle
```

No FP8 or NVFP4 checkpoint of SeamlessM4T v2 exists, so `--quantization fp8`
quantizes the original FP32 checkpoint while it builds the engines
(`quantization.py`); FP8 weights are never stored. The recipe follows the
ModelOpt guidelines for encoder-decoder audio and translation models (all
matmul projections, static per-tensor scales, max calibration):

| Part | Precision |
| --- | --- |
| Encoder self-attention q, k, v, out and ffn fc1, fc2 (24 layers); decoder self-attention q, k, v, out, cross-attention q, k, v, out and ffn fc1, fc2 (24 layers): 384 projections | FP8 W8A8: weight scale `amax / 448`, static input scale, FP32 Dequantize |
| q, k and v of one self-attention; k and v of one cross-attention | One shared weight scale (the largest amax of the group), as they read one input |
| Token embedding, sinusoidal positions, head, layer norms, attention core | FP32 as in the unquantized build |

The input scales (`fp8_activation_scales.json`) are `amax / 448` from ModelOpt
`FP8_DEFAULT_CFG` on the FP32 model in PyTorch, over 512 WMT16 validation
sentences (cs, de, fi, ro, ru, tr to and from English) translated greedily, so
the decoder and the cross-attention see decode-time inputs
(`calibrate_fp8_scales.py`). No projection is an outlier (the largest input
scale is 6.1 times the median of its kind; the limit is 20 times). An entry is
keyed by the model config and also stores the first 8 values of the final
decoder norm weight, so another checkpoint of the same config is refused, as
are a checkpoint that is already quantized and any format but `fp8`. The
attention is explicit (FP32 scores), so the attention output projections are
quantized as well.

Measured with TensorRT 11.4, batch 1, the engines driven like the runtime
(source encoded once, decoder inputs copied in and logits copied to the host
every step, argmax on the host; all builds of a GPU in one job, medians of 7
interleaved rounds). The request is the first premerge input (English to
French) with 64 decoder steps; the real translation stops after 16:

| Build | Plans | Bundle | Request (64 steps) B200 / B300 | Request (16 steps, to EOS) B200 / B300 |
| --- | --- | --- | --- | --- |
| FP32 | 6233 MiB | 6.55 GB | 482.6 / 462.3 ms | 124.7 / 119.5 ms |
| FP16 (default) | 3121 / 3621 MiB | 3.29 / 3.81 GB | 93.2 / 87.5 ms | 24.0 / 22.5 ms |
| FP8 (on FP32) | 3074 MiB | 3.24 GB | 132.5 / 125.5 ms (0.70x / 0.70x of FP16) | 34.0 / 32.2 ms |

FP8 is 3.6x faster than FP32 but 1.42x / 1.43x slower than the FP16 default,
because its GEMMs write FP32 and the rest of the network (attention, norms,
head) stays FP32. One decoder step takes 1.93 / 1.82 ms in FP8, the encoder
1.09 / 1.05 ms. TensorRT 11.1 builds the FP8 engines too (B300: request 129.9
ms; KL 0.0035 and no non-finite value on the set below).

Quality on 224 held-out WMT14 and WMT16 test sentences (16 per direction, 14
directions: cs, de, fi, fr, ro, ru, tr to and from English), none used for
calibration. KL is KL(reference || engine) per token on the 6302 tokens of the
PyTorch FP32 greedy translations, teacher-forced; the original checkpoint is
FP32, so PyTorch FP32 (eager attention, no TF32) is the reference. BLEU and
chrF are against the WMT references (sacrebleu). B200 and B300 give the same
values:

| Engine | KL mean | KL p99 | Top-1 | Same greedy translation as PyTorch FP32 | BLEU | chrF |
| --- | --- | --- | --- | --- | --- | --- |
| PyTorch FP32 | 0 | 0 | 1.000 | 100% | 32.83 | 58.28 |
| PyTorch BF16 | 0.00013 | 0.0008 | 0.998 | 92.4% | 32.56 | 58.11 |
| FP32 engine | 0.00000 | 0.00000 | 1.000 | 100% | 32.83 | 58.28 |
| FP8 engine | 0.0036 | 0.025 | 0.989 | 73.2% | 32.83 | 58.45 |

The translation quality against the WMT references does not change. No logit
or encoder output was non-finite in the 6302 teacher-forced steps, in the 224
greedy translations, or in 9 stress requests decoded for the full 126 steps
(random token ids, one repeated token and 125 tokens of repeated text, each to
French, Chinese and Russian; and the 42 stress requests of the precision
section). The FP8 translations of the three premerge
inputs equal the FP32 ones.

Also measured, not used: a weight scale per q, k and v projection (KL 0.0036,
same speed; the shared scale is kept, since per-projection q, k and v scales
gave a wrong engine in the qwen2_5_omni family), and FP16 instead of FP32 Dequantize (same KL, 1.13x to
1.15x slower per request).

NVFP4 was measured and is not shipped: it is not faster than FP8 and loses 4.5
to 7.8 times the FP8 KL (the limit is about 2 times). In this FP32 network
TensorRT 11.4 finds no kernel for the NVFP4 dynamic quantize of an FP32
activation (`Could not find any implementation`), so the NVFP4 projections
cast their input to FP16 first. NVFP4 uses `add_dynamic_quantize`, per-16
E4M3 block scales, `weight_scale_2 = amax / (6 * 448)` and the FP8 input scale
over 6; the projections not listed as NVFP4 stay FP8. Request ratios are
against the FP8 build of the same job:

| NVFP4 layout | Plans | Request vs FP8, B200 / B300 | KL vs FP32 | KL / FP8 KL | Top-1 | BLEU |
| --- | --- | --- | --- | --- | --- | --- |
| All projections | 2618 MiB | 0.86x / 0.80x | 0.0281 | 7.8x | 0.959 | 32.17 |
| All projections, BF16 input | 2619 MiB | 0.84x / 0.80x | 0.0273 | 7.6x | 0.961 | 31.72 |
| fc1 and fc2 | 2740 MiB | 0.99x / 0.92x | 0.0208 | 5.8x | 0.965 | 32.19 |
| fc1 and fc2, layers 2 to 21 | 2795 MiB | 0.99x / 0.93x | 0.0160 | 4.5x | 0.970 | 32.59 |
| fc1 only | 2906 MiB | 1.01x / 0.96x | 0.0174 | 4.9x | 0.970 | 32.43 |

`tests/test_quantization.py` covers the FP8 recipe, the scale file, the shared
weight scales, the rejected requests and tiny FP32 / FP16 / FP8 engines; the
`seamless-m4t-v2-large-text-fp8` manifest runs the FP8 bundle through the
native runtime (the first 6 tokens equal to PyTorch FP32, the end-of-sequence
token reached and the expected word present).
