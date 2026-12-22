# PoolFormer Family

Self-contained TensorRT-Model-Connect family for `PoolFormerForImageClassification`
(`sail/poolformer_s12`, Apache-2.0), exposing the public `image_to_class_scores`
semantic Task SDK contract.

## Scope

- Precision: strongly typed fp16 by default, or FP32 with `--precision fp32` (TF32
  disabled). Input pixels and output logits are FP32 in both. fp16 builds can add
  `--quantization fp8` (see [FP8 quantization](#fp8-quantization)).
- Topology: single GPU, batch size 1, fixed 224x224 crop input.
- Preprocessing: aspect-ratio-preserving Pillow 13 bicubic shortest-edge resize
  (`int(size / crop_pct)`) followed by center crop and RGB ImageNet normalization
  in native C++.
- Output: raw ImageNet-1k logits (`ScoreKind::Logit`) with consecutive `id2label`
  class names.

## Build and Run

```bash
python3 -m tensorrt_model_connect build sail/poolformer_s12 \
  --revision 01bcf57546aceaccba581172497434bb0b377749 \
  -o poolformer-s12.bundle

trtmc classify poolformer-s12.bundle \
  --runtime-root /path/to/runtime \
  --task image_to_class_scores \
  --image /path/to/image.png
```

## Precision

fp16 is the default: 2.3x to 2.6x faster than FP32 at the same accuracy. The last
stage carries values up to about 6000, where fp16 rounds in steps of 4 and drops the
block updates, and its squared deviations overflow fp16 in the GroupNorm. The fp16
engine therefore keeps the residual stream, the layer scales and the GroupNorm
statistics in FP32; the token mixer, the MLP convolutions, the patch embeddings and the
classifier run in fp16. An all-fp16 engine reached 0% top-1 (fp16 GroupNorm
statistics) and 36.6% (FP32 statistics, fp16 residual stream).

TensorRT 11.5, batch 1, medians of interleaved runs; 1,000 ImageNet validation images,
logits against the Transformers FP32 model (top-1 accuracy 78.6% on these images):

| Item | FP32 | fp16 (default) |
|---|---|---|
| Latency B200, eager / CUDA graph | 1.078 / 0.968 ms | 0.463 / 0.391 ms (2.3x / 2.5x) |
| Latency B300, eager / CUDA graph | 1.021 / 0.921 ms | 0.417 / 0.356 ms (2.4x / 2.6x) |
| Plan size | 46.6 MiB | 24.2 MiB |
| Top-1 accuracy | 78.6% | 78.6% |
| Top class equal to Transformers | 100% | 100% |
| Mean KL to Transformers / largest logit error | 3e-7 / 0.007 | 3e-6 / 0.047 |
| Non-finite logits | 0 | 0 |

The fp16 E2E case (`poolformer-s12-fp16`) bounds the largest logit error of the test
image at 0.05 (measured 0.010 on B200 and B300); the FP32 case keeps its 2e-3 bound.

## FP8 quantization

`--quantization fp8` (with the default fp16 precision) self-quantizes the original
checkpoint at build time; the default stays `--quantization none`. No FP8 or NVFP4
PoolFormer checkpoint exists on the Hub, and no official quantization config.

| Choice | Decision |
|---|---|
| Quantized | `output.conv1` and `output.conv2` of all 12 blocks (24 MLP 1x1 convolutions), with an FP8 weight and a static FP8 input |
| fp16 / FP32 | patch embeddings, pooling token mixer, GroupNorms, classifier (fp16); residual stream, layer scales and GroupNorm statistics (FP32), as in the fp16 engine |
| Weight scale | per tensor, `amax / 448` of the original weight, at build time; FP8 weights are not stored |
| Activation scale | static, per tensor; ModelOpt `FP8_DEFAULT_CFG` (max calibration) over 500 ImageNet validation images (`calibrate_fp8_scales.py`), stored in `fp8_activation_scales.json` for this checkpoint; no scale above 20x the median of its kind |
| Dequantize type | fp16; no non-finite logit on 1,000 held-out images |
| Refused | FP32 precision, another checkpoint (no scales), an already quantized checkpoint, other `--quantization` values |

TensorRT 11.5, batch 1, medians of interleaved runs; 1,000 held-out ImageNet validation
images (not used for calibration), logits against the Transformers FP32 model:

| Item | fp16 (default) | FP8 |
|---|---|---|
| Latency B200, eager / CUDA graph | 0.463 / 0.391 ms | 0.464 / 0.386 ms (1.00x / 1.01x) |
| Latency B300, eager / CUDA graph | 0.417 / 0.356 ms | 0.421 / 0.358 ms (0.99x / 0.99x) |
| Plan size | 24.2 MiB | 16.1 MiB (-34%) |
| Top-1 accuracy (Transformers FP32: 78.6%) | 78.6% | 78.3% to 78.4% |
| Top class equal to Transformers | 100% | 97.6% to 97.8% |
| Mean KL to Transformers / largest logit error | 3e-6 / 0.047 | 4.3e-3 / 0.88 |
| Non-finite logits | 0 | 0 |

FP8 gives no speedup at batch 1: the 1x1 convolutions on 56x56 to 7x7 feature maps are
too small for FP8 to matter. It makes the plan a third smaller at a 0.2 to 0.3 point
top-1 cost. The plan inspector shows 36 layers with FP8 inputs (the 24 convolutions and
their fused Quantize kernels). Quantizing patch embeddings 1 to 3 as well made the plan
14.3 MiB but not faster (1.01x to 1.03x) and the top-1 78.1% to 78.3%, so they stay
fp16; the first patch embedding has 3 input channels. NVFP4 does not apply to
convolutions.

The premerge case `poolformer-s12-fp8` builds the FP8 bundle and runs the native
runtime on the test image with its own bounds: largest logit error 1.0 and logit
cosine 0.99 against Transformers FP32 (measured 0.34 to 0.41 and 0.9961 to 0.9963 on
B200 and B300). With every activation scale x0.3 the error is 0.69 to 0.76 and the
cosine 0.966 to 0.968, with x0.1 5.6 and 0.05: both fail.
