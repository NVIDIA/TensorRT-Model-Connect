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

## Validation

```bash
PYTHONPATH=core/builder:apps/benchmark:. python3 -m tools.model_ci validate
PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest families/plbart/tests -m "not gpu and not trt" -q
TRTMC_BINARY=<build>/trtmc TRTMC_RUNTIME_ROOT=<build> TRTMC_NATIVE_BUILD_DIR=<build> \
  PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest \
  families/plbart/tests/test_e2e.py --e2e-model plbart -q
```
