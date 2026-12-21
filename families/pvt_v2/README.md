# PVTv2-B0

This family builds the [OpenGVLab PVTv2-B0 checkpoint](https://huggingface.co/OpenGVLab/pvt_v2_b0) for the native `image_to_class_scores` Task. Pass one RGB image per request. The runtime bilinearly resizes it to 224 × 224 and returns 1,000 checkpoint-order logits with their labels and vocabulary identifier.

The single-GPU TensorRT builder supports FP32, FP16, and BF16. Normalization, attention, spatial averaging, and output scores use FP32. Reduced precision applies to the attention and expanding MLP projections within the encoder. The MLP down-projection stays in FP32. See the repository's [asset licenses](../../ASSET_LICENSES.md) for the test photograph.

## Quantization

FP8 and NVFP4 are not used; the build rejects quantization. This was not
measured on GPU for this family.

- The checkpoint has 3.7M weights (about 15 MB in fp32), so the engine is not
  bound by weight reads.
- One 224 x 224 image takes about 0.55 GMAC. 76% of it is in linear layers,
  but the stage widths are only 32, 64, 160 and 256 (MLP up to 1024) on 3136,
  784, 196 and 49 tokens: the largest GEMM is 3136 x 32 x 256 (0.05 GMAC).
  The rest is spread over small convolutions (patch embeddings, spatial
  reduction, 3 x 3 depthwise convolutions in the MLP). These GEMMs are too
  small for FP8 to shorten the engine time, which is set by the number of
  layers and kernel launches.
- The FP16 and BF16 builds already keep the MLP down-projection, attention and
  normalization in FP32 for accuracy, which leaves even less work for FP8.
- NVFP4: the GEMMs are neither weight-bound nor math-bound at batch one, so
  FP4 weights would not shorten the engine time.
