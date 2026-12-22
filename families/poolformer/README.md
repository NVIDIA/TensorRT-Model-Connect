# PoolFormer Family

Self-contained TensorRT-Model-Connect family for `PoolFormerForImageClassification`
(`sail/poolformer_s12`, Apache-2.0), exposing the public `image_to_class_scores`
semantic Task SDK contract.

## Scope

- Precision: strongly typed fp16 by default, or FP32 with `--precision fp32` (TF32
  disabled). Input pixels and output logits are FP32 in both.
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
