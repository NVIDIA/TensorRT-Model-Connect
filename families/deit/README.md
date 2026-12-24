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

## FP8 quantization

`--quantization fp8` (with the default fp16 precision) quantizes the original
checkpoint at build time. Query, key, value, `intermediate.dense` and
`output.dense` of all 12 layers (60 projections) get per-tensor FP8 weights
(amax / 448) and static activation scales from `fp8_activation_scales.json`.
The scales were calibrated once with `calibrate_fp8_scales.py` (largest input
of each projection over 500 ImageNet validation images, divided by 448); FP8
weights are never stored. Dequantize and the GEMMs run in fp16; the attention
output projection, patch convolution, embeddings, layer norms, attention
matmuls and both classifiers are not quantized. FP8 with `--precision fp32`
raises, and so does a checkpoint without calibrated scales.

TensorRT 11.5, batch 1, CUDA graph, 384x384 (the family builds one image per
request):

| Build | B200 | B300 | Plan |
|---|---|---|---|
| fp16 (default) | 0.526 ms | 0.557 ms | 173 MiB |
| fp16 + FP8 | 0.481 ms (1.09x) | 0.441 ms (1.26x) | 100 MiB |

On 1000 other ImageNet validation images the FP8 engine predicts the same
class as the Transformers FP32 model on 997 of 1000 on B200 and 996 on B300
(top-1 accuracy 85.6%, the same as the FP32 model), mean KL 0.0012, mean
largest logit error 0.30 (at most 1.8), and no non-finite output. Also
quantizing the attention output projection was 3% faster but less accurate
(994 of 1000, mean KL 0.0015, largest logit error 3.3), so it stays fp16.
