# ColModernVBERT document relevance

Supports the publisher's `Qdrant/colmodernvbert` ONNX checkpoint through `text_image_to_relevance`. The native runtime owns query tokenization, Lanczos image resizing, a 4×4 patch grid plus global view, and MaxSim over all 128-dimensional token features. Two TensorRT components execute the publisher's complete image and query encoding paths, in FP16 by default and in FP32 with `--precision fp32`. Fused ONNX vision attention is expressed as standard mathematical attention operations.

The initial profile accepts one square UInt8 RGB document with side 1–4096, resized to 2048×2048 and split into seventeen 512×512 tiles. Queries are ASCII with at most 512 tokens including the publisher's ten augmentation tokens and sequence framing. Other image aspect ratios, batching, quantization, and caches are rejected.

Run `PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest families/colmodernvbert/tests --e2e-model colmodernvbert -q` with `TRTMC_COLMODERNVBERT_MODEL_DIR`, `TRTMC_RUNTIME_ROOT`, and `TRTMC_BINARY` set. The independent reference is the publisher's FastEmbed 0.9.1 implementation running the original checkpoint through ONNX Runtime. The full relevance score must match within 0.01 for the FP32 build and 0.1 for the FP16 build; all preprocessed tile values must match within 2/255. All four document cases are premerge tests. Generated validation artifacts stay outside the source tree.

## Precision

An FP16 build converts every floating-point value of both components (weights, constants, casts and activations, including the SigLIP tower, the ModernBERT encoder, layer norms and softmax) to FP16 and keeps the FP32 pixel input and FP32 embedding output, so the native runtime is the same for both builds. Keeping the layer norms, or the layer norms and the softmax, in FP32 did not reduce the score error (0.0209 and 0.0242 against 0.0211 mean on the set below).

Measured with TensorRT 11.5 at batch 1 (engine time; a document runs the 17-tile image component, a query the 32-token query component) and on the 500 queries and 500 pages of `vidore/docvqa_test_subsampled` against the FP32 build:

| Build | B200 document / query | B300 document / query | Engines | MaxSim score error (mean) | Same top-1 page | nDCG@5 |
|---|---|---|---|---|---|---|
| FP32 | 90.7 / 2.18 ms | 86.3 / 2.18 ms | 1.47 GiB | 0 | 100% | 0.525 |
| FP16 (default) | 6.0 / 0.72 ms | 5.7 / 0.95 ms | 0.75 GiB | 0.021 (0.2%) | 98.0% | 0.523 |

The FP16 build is 15x faster per document on both GPUs and 2.3x (B300) to 3.0x (B200) faster per query. Running only the SigLIP tower in FP16 gives 14.5 ms per document on B200 with nDCG@5 0.527.
