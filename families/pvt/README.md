# PVT

This family builds the
[Zetatech/pvt-tiny-224](https://huggingface.co/Zetatech/pvt-tiny-224)
Pyramid Vision Transformer classifier (13.2M weights) as one FP32 TensorRT
engine with 224 x 224 input, batch one and one GPU. The builder sets the
primary Task to `image_to_class_scores`. Rebuild existing `classification`
bundles for the new Task. The classifier produces logits in checkpoint order.
The manifest compares the native output with the Transformers model in FP32.

## Inference

Pass one contiguous RGB image as HWC float32 pixels in [0, 1]. The family
resizes the full image to the checkpoint dimensions and normalizes each
channel. The pinned checkpoint uses bicubic resizing.

The SDK returns all 1,000 logits for PVT Tiny with their checkpoint labels.
Use the class index as the identifier because labels can repeat. The
`classify` command reports the largest logit as `top_score`. To recover
the former top-class probability, apply softmax across the full score vector
and take its maximum.

## CLI and benchmark

From the source root, set `TRTMC_RUNTIME_ROOT` to the native build directory
and `BUNDLE` to the rebuilt PVT Tiny bundle. Both commands below use the
first RGB image from the seeded reference test (37 rows by 83 columns).

```bash
"$TRTMC_RUNTIME_ROOT/trtmc" classify "$BUNDLE" --runtime-root "$TRTMC_RUNTIME_ROOT" \
  --image families/pvt/tests/data/asymmetric.ppm --task image_to_class_scores

python3 apps/benchmark/trtmc-bench run --manifest-root families \
  --model pvt-tiny --case pvt-tiny-asymmetric-images --bundle "$BUNDLE" --no-build \
  --runtime-root "$TRTMC_RUNTIME_ROOT" --worker "$TRTMC_RUNTIME_ROOT/trtmc_benchmark_worker" \
  --warmup 3 --iterations 10 --telemetry off --output /tmp/pvt-benchmark
```

## Quantization

FP8 and NVFP4 are not used; the build accepts only FP32 and rejects
quantization. This was not measured on GPU for this family. The FP8 recipes in
this repository run on an fp16 graph, so an fp16 build would come first.

- The checkpoint has 13.2M weights (about 53 MB in fp32, about 7 microseconds
  to read at about 8 TB/s), so the engine is not bound by weight reads.
- One 224 x 224 image takes about 1.9 GMAC. 86% of it is in linear layers
  (attention projections and MLPs), but these GEMMs are small: stage widths
  are 64, 128, 320 and 512 on 3136, 784, 196 and 50 tokens, so the largest
  GEMM is 3136 x 64 x 512 (0.2 GMAC), with one dimension of only 64 or 128 in
  the first two stages. Spatial reduction of the keys and values keeps
  attention at 4% of the work. At this size the engine time is set by the
  number of layers and kernel launches, not by the math that FP8 would speed
  up.
- NVFP4: the GEMMs are neither weight-bound nor math-bound at batch one, so
  FP4 weights would not shorten the engine time.
