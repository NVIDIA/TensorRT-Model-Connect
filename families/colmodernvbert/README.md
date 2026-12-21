# ColModernVBERT document relevance

Supports the publisher's `Qdrant/colmodernvbert` ONNX checkpoint through `text_image_to_relevance`. The native runtime owns query tokenization, Lanczos image resizing, a 4×4 patch grid plus global view, and MaxSim over all 128-dimensional token features. Two FP32 TensorRT components execute the publisher's complete image and query encoding paths. Fused ONNX vision attention is expressed as standard mathematical attention operations.

The initial profile accepts one square UInt8 RGB document with side 1–4096, resized to 2048×2048 and split into seventeen 512×512 tiles. Queries are ASCII with at most 512 tokens including the publisher's ten augmentation tokens and sequence framing. Other image aspect ratios, batching, quantization, and caches are rejected.

Run `PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest families/colmodernvbert/tests --e2e-model colmodernvbert -q` with `TRTMC_COLMODERNVBERT_MODEL_DIR`, `TRTMC_RUNTIME_ROOT`, and `TRTMC_BINARY` set. The independent reference is the publisher's FastEmbed 0.9.1 implementation running the original checkpoint through ONNX Runtime. Both full relevance scores must match within 0.01; all preprocessed tile values must match within 2/255. Generated validation artifacts stay outside the source tree.
