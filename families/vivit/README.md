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
GPU computation uses TensorRT operators. Batch size is one; quantization,
parallel execution, other frame counts, resolution changes and KV caches are
explicitly rejected. The published PyTorch state dictionary is loaded with
`weights_only=True`.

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
