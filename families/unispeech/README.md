# UniSpeech Large frame features

The UniSpeech family builds the speech encoder of
[microsoft/unispeech-large-1500h-cv](https://huggingface.co/microsoft/unispeech-large-1500h-cv/tree/4e1a2ace9d4d4ef4bafd208826ef02af0336ad7e)
as a single-GPU TensorRT bundle (fp16 by default) for the existing `audio_features` Task.
It returns the final contextual encoder frames for one mono 16 kHz waveform
with 400 to 32,000 samples. Each frame contains 1024 values, with a hop of
320 input samples. The runtime applies the checkpoint's waveform normalization.

```bash
python -m tensorrt_model_connect build microsoft/unispeech-large-1500h-cv \
  --revision 4e1a2ace9d4d4ef4bafd208826ef02af0336ad7e -o unispeech-large-1500h-cv.bundle
trtmc extract-audio-features unispeech-large-1500h-cv.bundle --input speech.wav
```

The checkpoint test compares the native encoder with the pinned Transformers
reference on LibriSpeech clips of two lengths and the shortest supported
silent input. See [ASSET_LICENSES.md](../../ASSET_LICENSES.md) for the speech
fixture's provenance.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/unispeech/tests --e2e-testcase unispeech-large-1500h-cv -q
```

Set `TRTMC_BINARY` and `TRTMC_RUNTIME_ROOT` to your native build and
`TRTMC_UNISPEECH_MODEL_DIR` to the pinned checkpoint if it is stored outside
the local Hugging Face cache.

## Precision

The default build is fp16; `--precision fp32` builds the previous float32 engine
(TF32 off). In fp16 the convolutions, projections and attention run in fp16; every
layer norm takes its statistics and affine term in float32. The engine still reads
the float32 waveform and writes float32 frames, so the runtime and the bundle
format do not change.

TensorRT 11.5, request time (waveform upload, engine, frame download), median of 7
rounds of 20 requests on LibriSpeech speech, B200 / B300:

| Clip | fp32 | fp16 (default) | Speedup |
|---|---|---|---|
| 0.5 s | 4.18 / 4.06 ms | 0.87 / 0.93 ms | 4.8x / 4.3x |
| 1 s | 4.23 / 4.09 ms | 0.87 / 0.93 ms | 4.9x / 4.4x |
| 2 s | 4.95 / 4.77 ms | 0.92 / 1.01 ms | 5.4x / 4.7x |

The plan is 1207 MiB in fp32 and 605 / 608 MiB in fp16.

Quality against the Transformers fp32 encoder on 798 windows from 399 LibriSpeech
test clips (the first 2 s and about 1 s from the middle of each clip): the mean
per-frame cosine similarity is 0.99999 and the mean relative error 0.3% to 0.4%.
The checkpoint's phoneme CTC projection (`ctc_proj`, not part of the bundle) gives
the same argmax phoneme on 99.9% / 99.86% of frames, with a mean KL of 1.2e-5 /
2.7e-5 against the fp32 frames. No fp16 frame is non-finite on the test windows or on silence, white
noise, clipped loud speech, a square wave and the shortest accepted input.

The fp16 premerge case bounds the relative error of the two speech inputs at 0.02
and their mean per-frame cosine similarity at 0.999 (measured 0.002 and 0.999997),
and the relative error of the silent input at 0.3 (measured 0.05 to 0.06).


## FP8 quantization

`--quantization fp8` builds FP8 self-quantization of the encoder projections on
the fp16 graph (`--precision fp16`, the default; FP8 with the fp32 graph is
refused). The default build stays unquantized. No FP8 or NVFP4 checkpoint and no
official quantization config exist for this model, so the recipe is the public
ModelOpt / TensorRT one for speech encoders: every linear of every encoder layer,
per-tensor scales.

- Quantized (144 projections): `q_proj`, `k_proj`, `v_proj`, `out_proj`,
  `intermediate_dense` and `output_dense` of all 24 layers. Each becomes
  `input -> Quantize -> Dequantize(fp16) -> MatMul <- Dequantize(fp16) <- FP8 weight`.
- Unquantized: the feature-encoder and positional convolutions, the feature
  projection and the norms.
- Weights are quantized while the graph is built (one scale per tensor,
  `max(abs(weight)) / 448`); FP8 weights are never stored.
- Activation scales are static, one per projection, in
  `fp8_activation_scales.json`. `calibrate_fp8_scales.py` (developer tool, not
  used by the build) records `max(abs(input)) / 448` over 2 s windows (up to four
  per clip) of 192 LibriSpeech validation clips (96 `clean`, 96 `other`) through
  the Transformers fp32 encoder. No scale is above 10.4x the median of its
  kind. A checkpoint without an entry is refused and the error names the tool; an
  already quantized checkpoint is refused.

TensorRT 11.5, same measurement as in "Precision"; request time, B200 / B300:

| Clip | fp16 (default) | fp16 + FP8 | FP8 vs fp16 |
|---|---|---|---|
| 0.5 s | 0.89 / 0.97 ms | 0.87 / 0.83 ms | 1.02x / 1.17x |
| 1 s | 0.87 / 0.92 ms | 0.85 / 0.79 ms | 1.03x / 1.17x |
| 2 s | 0.92 / 1.00 ms | 0.94 / 0.86 ms | 0.98x / 1.17x |

The plan is 47% smaller (605 / 608 to 320 MiB). The plan inspector shows FP8 GEMM
kernels (FP8 activation and FP8 weight) for the quantized projections: four per
layer, since q, k and v share one GEMM. Inputs of at most 2 s are bound by kernel
launches on B200, so there FP8 is about as fast as fp16 and the gain is the plan
size.

Quality against the Transformers fp32 encoder on the 798 test windows of
"Precision" (B200 / B300); "phoneme agreement" is the share of frames where the
checkpoint's phoneme CTC projection picks the same phoneme as on the fp32 frames:

| Engine | Mean frame cosine | Relative error | Phoneme agreement | Phoneme KL |
|---|---|---|---|---|
| fp16 | 0.99999 | 0.3% / 0.4% | 99.9% / 99.86% | 1.2e-5 / 2.7e-5 |
| fp16 + FP8 | 0.9986 | 5.4% | 97.3% | 0.009 |
| FP8, activation scales x0.3 | 0.970 | 25% | 84% | 0.25 |
| FP8, activation scales x0.1 | 0.506 | 90% | 64% | 1.56 |

No FP8 frame is non-finite on the test windows or on the stress inputs listed in
"Precision". Leaving `out_proj` in fp16 (agreement 97.4% to 97.5%, 343 MiB) or
`output_dense` in fp16 (97.9%, 416 MiB, 3% slower on B200) was not clearly better.

The FP8 premerge case bounds the relative error of the two speech inputs at 0.12
and their mean per-frame cosine similarity at 0.99 (measured 0.051 to 0.054 and
0.9986 on B200 and B300). The silent input is only checked to be finite: its
near-zero frames have no stable relative error under FP8 (measured 0.29 to
1.12). Builds with every activation scale multiplied by 0.3 (relative error
0.24) or 0.1 (0.87) fail the case on both GPUs.
