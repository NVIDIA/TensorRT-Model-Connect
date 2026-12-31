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


## FP8 quantization study (not shipped)

`--quantization fp8` is not offered. FP8 was studied on top of the FP16 build
with TensorRT 11.5: per-tensor FP8 weights (max(abs(weight)) / 448) and static
per-tensor activation scales (max over 32 DocVQA pages and queries, disjoint from
the evaluation pages) as Quantize/Dequantize pairs in front of the projection
MatMuls, everything else FP16. Measured on 48 `vidore/docvqa_test_subsampled`
pages and queries against the FP32 build (document engine time):

| FP8 projections | B200 document | B300 document | Document token cosine (mean) | Score error (mean) | Same top-1 page |
|---|---|---|---|---|---|
| None (FP16 default) | 5.94 ms | 5.67 ms | 0.9993 | 0.027 | 96% |
| SigLIP: all 72 and the connector | 5.09 ms (1.17x) | 4.84 ms (1.17x) | 0.960 | 0.26 | 60% |
| SigLIP: all but fc2 (60) | 5.85 ms (1.02x) | 5.62 ms (1.01x) | 0.967 | 0.24 | 67% |
| SigLIP: q/k/v and fc1 (48) | 5.96 ms (1.00x) | - | 0.975 | 0.21 | 75% |
| SigLIP: q/k/v (36) | 5.69 ms (1.04x) | - | 0.986 | 0.16 | 79% |
| SigLIP: fc1 (12) | 6.12 ms (0.97x) | - | 0.988 | 0.15 | 85% |
| SigLIP and ModernBERT (251) | 5.04 ms (1.18x) | - | 0.942 | 0.35 | 54% |

Not shipped: only the builds with FP8 on every SigLIP projection are faster
(1.17x to 1.18x), and they move the document token embeddings far from FP32 and
change the top-1 page for 40% to 46% of the queries. Smaller subsets gain at most 4% and still
lose quality. Projection GEMMs are 42% of the FP16 document time; attention, the patch convolution and
elementwise kernels make up the rest. The ModernBERT projections add no speed
and have activation outliers (largest input amax 4983 against a median of 12).
This matches the ColPali study, where FP8 in the SigLIP tower lowered the
document token cosine from 0.955 to 0.885. NVFP4 is not built: it is lossier than
FP8 and the projections are a minority of the time.
