# ViViT

This family runs `google/vivit-b-16x2` at revision
`fc341053d36b42d446b3ffccdbd52452712a23f3` as TensorRT video classification (fp16 by
default, see "Precision").
The profile takes exactly 32 ordered RGB frames, uses the published bilinear
shortest-edge resize to 256 and center crop to 224, and returns all 400 Kinetics
class logits, the top class index, and its softmax probability.

The native `IVideoClassification` Task accepts interleaved RGB bytes or finite
RGB floats in [0,1]. Frames may have different source dimensions. The caller
selects and orders frames; the family does not decode or sample video files.
The CLI accepts the same sequence through repeated `--frame` arguments:

```bash
frames=()
for frame in frames/frame-{00..31}.png; do frames+=(--frame "$frame"); done
trtmc classify-video model.bundle "${frames[@]}"
```

The family owns Conv3D tubelets, positional embeddings, all twelve encoder
layers, the classification head, preprocessing and native orchestration. All
GPU computation uses TensorRT operators. Batch size is one; NVFP4, parallel
execution, other frame counts, resolution changes and KV caches are explicitly
rejected (FP8: see "FP8 quantization"). The published PyTorch state dictionary
is loaded with `weights_only=True`.

Select the pinned E2E with:

```bash
python -m pytest families/vivit/tests --e2e-model vivit -q
```

The test compares upstream intermediate tensors on a nondegenerate small
model, all logits and probabilities on natural-image and moving-pattern clips,
Pillow preprocessing, both public frame formats, the CLI, repeated requests,
and recovery after malformed clips. Plans and validation artifacts are external
to the source branch.

## Precision

The default build computes in fp16. Every layer norm takes its statistics and
affine term in fp32, the attention query is scaled before the score product, and
the engine still reads fp32 pixels and writes fp32 logits, so the runtime and the
bundle format are the same as before. `--precision fp32` builds the previous fp32
engine (TF32 off).

TensorRT 11.5, batch 1, one 32-frame clip, median of 7 interleaved rounds in one
job per GPU; engine time / request time (upload of the pixels, engine, download):

| Build | B200 | B300 | Plan |
|---|---|---|---|
| fp32 | 24.96 / 26.40 ms | 24.01 / 24.41 ms | 340.2 MiB |
| fp16 (default) | 1.87 / 3.33 ms (13.3x / 7.9x) | 1.67 / 2.06 ms (14.4x / 11.9x) | 175.4 MiB |

Quality against the Transformers fp32 model on 105 clips of the `test` and `val`
splits of `sayakpaul/ucf101-subset` (32 frames, every second frame from the middle
of the video), B200 and B300: the fp16 engine has the same top-1 class on all 105
clips and the same top-5 set; the largest logit error is 0.017 on average and
0.040 at most (fp32 engine: 2.5e-5). No logit is non-finite on these clips or on
all-zero, all-one, all-minus-one and Gaussian (x3) clips.

The fp32 premerge case `vivit-b-16x2-fp32` keeps its bounds. The fp16 case
`vivit-b-16x2-fp16` bounds the logit error at 0.1 and the top-class probability
error at 0.02 and requires the same top class (measured on its four clips: logit
error 0.010 to 0.017, probability error at most 0.0022, same top class).

## FP8 quantization

`--quantization fp8` builds FP8 self-quantization of the encoder projections on
the fp16 graph (`--precision fp16`, the default; FP8 with the fp32 graph is
refused). The default build stays unquantized. No FP8 or NVFP4 ViViT checkpoint
and no official quantization config exist, so the recipe starts from the public
ModelOpt / TensorRT ViT recipe (every linear of every encoder layer, per-tensor
scales) and leaves the attention output projection in fp16, which measured
better (below).

- Quantized (60 GEMMs): the query, key, value, intermediate and output
  projections of the 12 encoder layers. Each becomes `input -> Quantize ->
  Dequantize(fp16) -> MatMul <- Dequantize(fp16) <- FP8 weight`.
- Unquantized: the attention output projection, the tubelet projection, the
  norms and the classifier.
- Weights are quantized while the graph is built (one scale per tensor,
  `max(abs(weight)) / 448`); FP8 weights are never stored.
- Activation scales are static, one per projection, in
  `fp8_activation_scales.json`. `calibrate_fp8_scales.py` (developer tool, not
  used by the build; needs PyAV) records `max(abs(input)) / 448` over the first
  128 clips of the `train` split of `sayakpaul/ucf101-subset` through the
  Transformers fp32 model. No scale is above 3.3x the median of its kind. A
  checkpoint without an entry is refused and the error names the tool; an
  already quantized checkpoint is refused.

TensorRT 11.5, same jobs and clip as in "Precision"; engine time / request time,
B200 / B300:

| Build | B200 | B300 | Plan |
|---|---|---|---|
| fp16 (default) | 1.87 / 3.33 ms | 1.67 / 2.06 ms | 175.4 MiB |
| fp16 + FP8 (shipped) | 1.83 / 3.24 ms (1.02x / 1.03x) | 1.59 / 1.99 ms (1.05x / 1.04x) | 102.0 MiB (-42%) |
| fp16 + FP8, also the attention output | 1.84 / 3.29 ms | 1.60 / 2.00 ms | 95.3 MiB |

The plan inspector shows FP8 GEMM kernels for the quantized projections.

Quality against the Transformers fp32 model on the 105 `test` and `val` clips
(disjoint from the calibration clips), the same on B200 and B300:

| Engine | Same top-1 class | Top-5 overlap | Largest logit error (mean / max) | Mean KL |
|---|---|---|---|---|
| fp16 | 105 / 105 | 100% | 0.017 / 0.040 | 0.00001 |
| fp16 + FP8 (shipped) | 102 / 105 | 96.2% | 0.40 / 0.93 | 0.0033 |
| fp16 + FP8, also the attention output | 102 / 105 | 95.6% | 0.46 / 0.95 | 0.0050 |
| the latter, activation scales x0.3 | 90 / 105 | 81.1% | 3.4 / 7.2 | 0.27 |
| the latter, activation scales x0.1 | 15 / 105 | 22.7% | 13.8 / 21.5 | 3.5 |

No FP8 logit is non-finite on these clips or on the stress clips listed in
"Precision".

The premerge case `vivit-b-16x2-fp8` bounds the logit error at 0.8 and the
top-class probability error at 0.06 and requires the same top class (measured
on its four clips: logit error 0.30 to 0.35, probability error at most 0.019).
