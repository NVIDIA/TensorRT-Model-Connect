# ColPali document relevance

Supports `vidore/colpali-v1.3-hf` through `text_image_to_relevance`, returning the published sum-of-query-token MaxSim score. The family owns SigLIP image encoding, bidirectional PaliGemma prefix encoding, 128-dimensional normalized token embeddings, and native late interaction. It uses two FP32 TensorRT engines and no Python inference runtime.

The initial profile accepts one contiguous UInt8 RGB document of exactly 448×448 pixels, and one ASCII query of at most 1550 bytes before tokenization. The 50-token limit includes BOS, the publisher's `Query: ` prefix, ten augmentation tokens, and the final newline. Image resizing and longer or multilingual queries are rejected. All literal augmentation tokens remain attended, matching the official processor. There is no cache, batching, or quantized profile.

Build with `trtmc build "$CHECKPOINT" --output colpali.bundle --precision fp32`. Validate with `PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest families/colpali/tests --e2e-model colpali -q`, setting `TRTMC_COLPALI_MODEL_DIR`, `TRTMC_RUNTIME_ROOT`, and `TRTMC_NATIVE_BUILD_DIR` to the checkpoint, runtime libraries, and native build directory. The complete native relevance score must match the independent official processor/model at absolute error 0.01; both document cases are premerge tests.
