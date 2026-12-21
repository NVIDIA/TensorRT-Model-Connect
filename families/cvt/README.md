# CvT

This family builds `microsoft/cvt-13` at revision
`84e365a5f6a5ca987486abb25f3d8e5265cdc44d` for `image_to_class_scores`.
It reads `model.safetensors` and builds a strongly typed FP32 TensorRT graph
with three convolutional stages, depthwise Q/K/V projections, learned batch
normalization, and the final class-token head. Attention scales by the full
embedding width, matching CvT's reference implementation.

The native runtime reproduces the checkpoint's bicubic shortest-edge resize,
center crop, and RGB normalization. Results contain raw logits and the
checkpoint's labels in class order. The supported build uses one image, one
GPU, and a 224×224 crop.

Run the pinned checkpoint test after providing `TRTMC_BINARY`,
`TRTMC_RUNTIME_ROOT`, and `TRTMC_CVT_MODEL_DIR`:

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/cvt/tests --e2e-model cvt -q
```

The E2E oracle compares every native logit with the upstream Transformers
reference on nonsquare original and mirrored inputs.

Preprocessing accepts up to 16 million pixels in the source image, resized
image, and intermediate horizontal resize buffer.

## Quantization

FP8 and NVFP4 are not used, and no quantized engine was built or measured on
GPU for this family. The family builds fp32 only, and the FP8 recipes in this
repository run on an fp16 graph, so an fp16 build would come first.

- CvT-13 has 20.0M weights (about 80 MB in fp32, about 0.01 ms to read at
  about 8 TB/s): 19.0M in linears and 0.9M in convolutions (the patch
  embeddings and the depthwise 3 x 3 Q/K/V projections). At batch 1 the engine
  is not bound by weight reads.
- The GEMMs are small. Stage 1 runs 3136 tokens at width 64 (1 layer), stage 2
  784 tokens at width 192 (2 layers) and stage 3 197 tokens at width 384
  (10 layers); keys and values use stride-2 projections, so they have a quarter
  of the tokens. The whole model is about 4.5 GFLOPs per image, and the time is
  spread over many small depthwise convolution, batch norm, layer norm and
  attention kernels that FP8 does not change.
- The closest measured precedent is `timm_swin`: FP8 is 1.02x to 1.07x faster
  than fp16 for Swin tiny, small and base (TensorRT 11.4, batch 1). CvT-13 is
  smaller than Swin tiny, so less of its time is in GEMMs.
- NVFP4: TensorRT has no FP4 convolution, and 4-bit linear weights could save
  at most the weight-read time, which is already a few microseconds.
