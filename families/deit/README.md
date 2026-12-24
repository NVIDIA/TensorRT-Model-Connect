# Distilled DeiT image classification

The `deit` family qualifies
[facebook/deit-base-distilled-patch16-384](https://huggingface.co/facebook/deit-base-distilled-patch16-384)
for the `image_to_class_scores` task. It builds a single-image TensorRT engine
and returns the mean of the class-token and distillation-token logits with the
checkpoint's class labels.

The runtime accepts RGB input. It uses Pillow-compatible bicubic resize to the
configured square, center crops to the model's patch grid, and normalizes each
channel before patch projection. The family E2E checks all logits and labels
against Transformers. See [Asset Licenses](../../ASSET_LICENSES.md) for the
test photograph.

## Precision

The default precision is fp16: the encoder runs in fp16, while the layer-norm
statistics, the final layer norm and both classifiers stay float32.
`--precision fp32` builds the whole graph in float32 with TF32 off. The engine
input and the logits are float32 in both precisions, so the runtime is
unchanged.

| GPU (TensorRT 11.5, batch 1, CUDA graph, 384x384) | fp32 | fp16 | Speedup |
|---|---|---|---|
| B200 | 3.83 ms | 0.526 ms | 7.3x |
| B300 | 3.69 ms | 0.557 ms | 6.6x |

The plan shrinks from 335 to 173 MiB. On 1000 held-out ImageNet validation
images (`clip-benchmark/wds_imagenet1k`) the fp16 engine predicts the same class
as the Transformers FP32 model on 1000 of 1000 (top-1 accuracy 85.6% for both),
with a mean largest logit error of 0.025 (at most 0.60) and no non-finite
output. The largest residual-stream value on these images is 101.
