# PoolFormer Family

Self-contained TensorRT-Model-Connect family for `PoolFormerForImageClassification`
(`sail/poolformer_s12`, Apache-2.0), exposing the public `image_to_class_scores`
semantic Task SDK contract.

## Scope

- Precision: strongly typed FP32 (TF32 disabled).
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
  --precision fp32 \
  -o poolformer-s12.bundle

trtmc classify poolformer-s12.bundle \
  --runtime-root /path/to/runtime \
  --task image_to_class_scores \
  --image /path/to/image.png
```
