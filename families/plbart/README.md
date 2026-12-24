# PLBART Model Family

Self-contained TensorRT-Model-Connect family for `PLBartForConditionalGeneration`
checkpoints (for example `uclanlp/plbart-base`) on the
`conditional_text_generation` Task.

## Architecture

- Post-norm encoder-decoder Transformer with learned positional embeddings
  (offset 2), scaled word embeddings (`sqrt(d_model)` when `scale_embedding` is
  enabled), embedding LayerNorm, exact erf-based GELU feed-forward layers, and
  `final_logits_bias`.
- Strongly typed TensorRT encoder (`encoder.plan`) and decoder (`engine.plan`)
  engines, fp16 by default (see Precision) or fp32 with TF32 disabled for exact
  parity against the PyTorch FP32 reference.
- Native C++ SentencePiece BPE tokenizer with `precompiled_charsmap`
  normalization, Fairseq offset alignment, PLBART special/language tokens, and
  `clean_up_tokenization` decoding.

## Precision

The default build is fp16; `--precision fp32` builds the previous fp32 engines
(TF32 off). In fp16 the projections (including the vocabulary projection),
attention and GELU run in fp16; the embedding sums, the residual stream, the
layer norms, the logits and every engine input and output stay float32, so the
runtime does not change. The largest projection output measured in Transformers
fp32 is about 49 (decoder fc2), far inside the fp16 range.

TensorRT 11.5, a source of 256 tokens, engine time of the encoder and of a
greedy request of 64 target tokens (the decoder runs the whole prefix at every
step; median of 7 rounds):

| GPU | fp32 encoder | fp16 encoder | fp32 request | fp16 request | Request speedup |
|---|---|---|---|---|---|
| B200 | 1.26 ms | 0.32 ms | 82.0 ms | 64.1 ms | 1.28x |
| B300 | 1.23 ms | 0.32 ms | 82.6 ms | 65.5 ms | 1.26x |

The encoder plan shrinks from 313 to 158 MiB and the decoder plan from 368 to
260 MiB. Quality on 96 Python functions of the Python standard library with
about 15% of the words replaced by one `<mask>` (sources up to 256 tokens),
teacher-forced on the original function (up to 128 tokens, 10,039 steps), fp16
engines against the Transformers fp32 model (TF32 off), no non-finite output:

| Check | B200 | B300 |
|---|---|---|
| Next-token KL, mean / max | 2e-6 / 5e-4 | 6e-6 / 3e-3 |
| Top-1 agreement | 99.96% | 99.94% |
| Greedy 64-token outputs equal to fp32 | 93 of 96 | 91 of 96 |

Every greedy output that differs leaves the fp32 path at a near tie: the fp32
gap between the two best logits at that step is at most 0.06. The fp16 E2E
cases check the same greedy tokens as the fp32 cases against the fp32
Transformers reference.

## FP8 quantization study (not shipped)

No FP8 or NVFP4 checkpoint of this model exists on Hugging Face, so FP8 W8A8
self-quantization of the encoder and decoder projections was measured on top of
the fp16 build with TensorRT 11.5. It is not shipped: it is not faster than fp16
and it changes the outputs much more than fp16 does.

Recipe (dense-model guideline, no official config exists): per-tensor weight
scale `max(abs(weight)) / 448`, static per-tensor input scale
`max(abs(input)) / 448` over 128 other masked standard-library functions run
teacher-forced through Transformers fp32 (the max calibration statistic of
ModelOpt `FP8_DEFAULT_CFG`; every scale is below 2.2x the median of its kind, so
no projection is an outlier), fp16 Dequantize unless noted; layer norms,
residual stream, attention core and vocabulary projection unchanged. Same
harness as the precision table above (96 functions), B200 / B300:

| Projections in FP8 | Encoder ms | Request ms | KL mean / max | Top-1 | Greedy outputs equal to fp32 |
|---|---|---|---|---|---|
| none (fp16) | 0.32 / 0.32 | 64.1 / 65.5 | 2e-6 / 5e-4, 6e-6 / 3e-3 | 99.96% / 99.94% | 93 / 91 of 96 |
| all | 0.23 / 0.22 | 65.3 / 66.0 | 8.4e-3 / 13.7 | 98.8% / 98.8% | 56 / 56 of 96 |
| all but the attention output projections | 0.23 / 0.23 | 64.9 / 65.2 | 6.6e-3 / 8.8, 8.0e-3 / 8.1 | 99.0% / 98.8% | 64 / 63 of 96 |
| encoder q/k/v, fc1, fc2 | 0.23 / 0.23 | 63.6 / 64.7 | 2.3e-3 / 0.89, 2.7e-3 / 2.2 | 99.3% / 99.3% | 71 / 70 of 96 |
| decoder q/k/v, fc1, fc2 | 0.32 / 0.32 | 65.4 / 65.5 | 4.0e-3 / 6.4, 4.1e-3 / 8.5 | 99.1% / 99.0% | 65 / 66 of 96 |
| all but the attention output projections, fp32 Dequantize | 0.29 / 0.28 | 77.3 / 77.2 | 6.9 / 30 (wrong output) | 7% / 7% | 1 / 1 of 96 |

The encoder in FP8 is 1.4x faster, but a request is 0.98x to 1.01x of fp16: the
64 decoder steps set the time, and each step is bound by launches and shape
setup, not by the GEMMs. FP8 with fp32 Dequantize in the fp16 graph gives wrong
outputs on both GPUs (a known TensorRT problem of fp32 Dequantize in fp16
graphs). Plans shrink from 158 to 118 MiB (encoder) and from 260 to 206 MiB
(decoder).

## Validation

```bash
PYTHONPATH=core/builder:apps/benchmark:. python3 -m tools.model_ci validate
PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest families/plbart/tests -m "not gpu and not trt" -q
TRTMC_BINARY=<build>/trtmc TRTMC_RUNTIME_ROOT=<build> TRTMC_NATIVE_BUILD_DIR=<build> \
  PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest \
  families/plbart/tests/test_e2e.py --e2e-model plbart -q
```
