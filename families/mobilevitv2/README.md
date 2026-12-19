# MobileViTv2

This family builds `apple/mobilevitv2-1.0-imagenet1k-256` at revision
`fe97dbe6d3334921e8ca1a8644c27d8ae4e44f76` for `image_to_class_scores`.
It owns a strongly typed FP32 TensorRT graph with inverted residuals,
nonoverlapping 2×2 patch folding, separable linear attention, and GroupNorm
across channels and both spatial dimensions. The classifier averages the final
spatial map and returns logits with checkpoint labels in their original order.

Native preprocessing uses Pillow-compatible bilinear resize to a 288-pixel
shortest edge, a 256×256 center crop, and BGR channels rescaled by 1/255.
The checkpoint publishes a PyTorch archive, loaded with `weights_only=True`;
install this family's `requirements.txt` for builds. The supported path uses
one image on one GPU, without quantization.

After setting `TRTMC_BINARY`, `TRTMC_RUNTIME_ROOT`, and
`TRTMC_MOBILEVITV2_MODEL_DIR`, run:

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/mobilevitv2/tests --e2e-model mobilevitv2 -q
```

The E2E test checks every logit against the upstream Transformers reference on
nonsquare original and mirrored inputs with distinct color-channel patterns.

## Quantization

The family builds FP32 only; FP8 and NVFP4 are not used and were not measured.
MobileViTv2-1.0 has 4.9M parameters and about 1.8 GFLOP per 256x256 image; the
largest model config (width 2.0) has 18M parameters. The graph is depthwise 3x3
convolutions, small 1x1 convolutions, separable linear attention and GroupNorm,
so a batch-1 call is bound by kernel launches and memory traffic rather than by
GEMM math. Depthwise convolutions have no FP8 GEMM path, and TensorRT does not
run NVFP4 on convolutions.
