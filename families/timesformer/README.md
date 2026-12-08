# TimeSformer video classification

The `timesformer` family builds [facebook/timesformer-base-finetuned-k400](https://huggingface.co/facebook/timesformer-base-finetuned-k400)
for the `video_classification` Task in FP32 on a single GPU. The checkpoint is
obtained separately under the publisher's CC BY-NC 4.0 terms. Its legacy weights
require PyTorch 2.10.0 or later and are loaded with `weights_only=True`.

The family builds a strongly typed TensorRT engine for divided temporal and
spatial attention. It keeps normalization, attention, residuals, reductions,
and logits in FP32 and disables TF32.

Pass exactly eight RGB frames in chronological order to
`IVideoClassification::classify`, or supply eight `--frame FILE` options to
`trtmc classify-video BUNDLE`. The family resizes the shortest edge to 224,
center crops, and normalizes RGB8. Float inputs in [0, 1] are rounded to the
nearest RGB8 value before resizing. The result contains 400 Kinetics-400 logits,
the winning class index, and its softmax score.

The family E2E compares all logits and the winning class against the pinned
Transformers reference. The fixture's provenance is in
[ASSET_LICENSES.md](../../ASSET_LICENSES.md).
