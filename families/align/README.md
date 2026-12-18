# ALIGN

This family builds `kakaobrain/align-base` (`AlignModel`) for
`text_image_to_relevance` as two fp32 TensorRT engines at batch 1: the
EfficientNet image tower on a 289 x 289 crop and the BERT-base text tower on a
64-token window. Precision is fp32 only, and the builder refuses quantization.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/align/tests --e2e-model align -q
```

The E2E needs `TRTMC_BINARY` and `TRTMC_RUNTIME_ROOT` set and the pinned
checkpoint in the local Hub cache.

## Quantization

FP8 and NVFP4 are not used, and no quantized engine was built or measured on
GPU for this family.

- Image tower: 55 EfficientNet blocks (width 2.0, depth 3.1). The 1x1
  convolutions hold about 49M weights and about 9 GMAC per image; the
  depthwise convolutions, squeeze-excite, batch norm and swish move the
  activations of every block. The closest measured precedent is
  `timm_efficientnet` (`efficientnet_b0`, same block design): FP8 on the 1x1
  convolutions was 0.94x to 0.99x of fp16 on B200 and B300 (TensorRT 11.4) and
  lost 1.6 ImageNet top-1 points, because those convolutions are limited by
  activation traffic, and FP8 depthwise convolutions are split into one
  convolution per group (15x slower). That study was not shipped.
- Text tower: 12 BERT-base layers (about 85M weights) on 64 tokens, about
  5 GMAC per query. The `bert` family FP8 gain is 1.04x to 1.07x over fp16 at
  512 tokens; at 64 tokens the GEMMs are smaller still.
- NVFP4: TensorRT has no FP4 convolution, and neither tower is bound by weight
  reads at batch 1 (about 0.7 GB of fp32 weights in total, about 0.09 ms at
  about 8 TB/s).
- The family builds fp32 only, so an fp16 build would come first.
