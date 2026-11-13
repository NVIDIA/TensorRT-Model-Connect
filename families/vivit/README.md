# ViViT

This family runs `google/vivit-b-16x2` at revision
`fc341053d36b42d446b3ffccdbd52452712a23f3` as FP32 TensorRT video classification.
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
GPU computation uses TensorRT operators. Batch size is one; FP16, quantization,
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
