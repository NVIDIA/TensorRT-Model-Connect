# TimeSformer video classification

The `timesformer` family builds [facebook/timesformer-base-finetuned-k400](https://huggingface.co/facebook/timesformer-base-finetuned-k400)
for the `video_classification` Task in FP16 (default) or FP32 on one GPU. The checkpoint is
obtained separately under the publisher's CC BY-NC 4.0 terms. Its legacy weights
require PyTorch 2.10.0 or later and are loaded with `weights_only=True`.

The family builds a strongly typed TensorRT engine for divided temporal and
spatial attention. With `--precision fp16` (the default) the transformer layers
run in FP16; the patch embedding, the position and time tables, the layer-norm
statistics, the final norm, the classifier and the engine I/O stay FP32. With
`--precision fp32` every layer runs in FP32 with TF32 off.

| Build (TensorRT 11.5, one clip) | B200 | B300 | Plan |
|---|---|---|---|
| fp32 | 10.88 ms | 10.31 ms | 465 MiB |
| fp16 (default) | 1.29 ms (8.5x) | 1.43 ms (7.2x) | 236 MiB |

On 100 held-out UCF101 clips (`sayakpaul/ucf101-subset`, the 75 `test` and the
first 25 `val` clips, eight evenly spaced frames) the fp16 engine picks the
same class as the FP32 Transformers model on every clip; its largest logit
difference is 0.006 to 0.010 (median per clip) and at most 0.026, and no output
is non-finite.

Pass exactly eight RGB frames in chronological order to
`IVideoClassification::classify`, or supply eight `--frame FILE` options to
`trtmc classify-video BUNDLE`. The family resizes the shortest edge to 224,
center crops, and normalizes RGB8. Float inputs in [0, 1] are rounded to the
nearest RGB8 value before resizing. The result contains 400 Kinetics-400 logits,
the winning class index, and its softmax score.

The family E2E compares all logits and the winning class against the pinned
Transformers reference. The fixture's provenance is in
[ASSET_LICENSES.md](../../ASSET_LICENSES.md).
