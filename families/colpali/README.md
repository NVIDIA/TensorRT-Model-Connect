# ColPali document relevance

Supports `vidore/colpali-v1.3-hf` through `text_image_to_relevance`, returning the published sum-of-query-token MaxSim score. The family owns SigLIP image encoding, bidirectional PaliGemma prefix encoding, 128-dimensional normalized token embeddings, and native late interaction. It uses two TensorRT engines and no Python inference runtime.

The initial profile accepts one contiguous UInt8 RGB document of exactly 448×448 pixels, and one ASCII query of at most 1550 bytes before tokenization. The 50-token limit includes BOS, the publisher's `Query: ` prefix, ten augmentation tokens, and the final newline. Image resizing and longer or multilingual queries are rejected. All literal augmentation tokens remain attended, matching the official processor. There is no cache or batching.

Build with `trtmc build "$CHECKPOINT" --output colpali.bundle`; FP16 is the default precision and `--precision fp32` builds the FP32 engines. Validate with `PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest families/colpali/tests --e2e-model colpali -q`, setting `TRTMC_COLPALI_MODEL_DIR`, `TRTMC_RUNTIME_ROOT`, and `TRTMC_NATIVE_BUILD_DIR` to the checkpoint, runtime libraries, and native build directory. The complete native relevance score must match the independent official FP32 processor/model at absolute error 0.01 for the FP32 build and 0.15 for the FP16 build; all document cases are premerge tests.

## Precision

An FP16 build runs the SigLIP tower, the Gemma prefix encoder and the projection in FP16 (the Gemma RMS normalization and the attention softmax stay in FP32, as in the official model code) and keeps FP32 engine inputs and outputs. BF16 is not offered: it is further from FP32 than FP16 (token cosine 0.960 against 0.988 for documents) and the official model gives finite FP16 results on all pages below.

Measured with TensorRT 11.5 at batch 1 (engine time; a document runs the vision engine and the 1030-token prefix encoder, a query the prefix encoder) and on 200 pages with one query each of `vidore/docvqa_test_subsampled`, against the official FP32 model:

| Build | B200 document / query | B300 document / query | Engines | Query / document token cosine (mean) | MaxSim score error (mean) | nDCG@5 |
|---|---|---|---|---|---|---|
| FP32 | 125.8 / 5.2 ms | 123.0 / 5.0 ms | 10.9 GiB | 1.0000 / 1.0000 | 0.00% | 0.646 |
| FP16 (default) | 13.1 / 1.7 ms | 14.2 / 1.6 ms | 5.5 GiB | 1.0000 / 0.988 to 0.991 | 0.25% | 0.646 |

The FP16 build is 8.7x (B300) to 9.6x (B200) faster per document and 3.0x to 3.2x per query. The official model run in FP16 gives document token cosine 0.994; run in BF16 it gives 0.957.
