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

## FP8 quantization

`--quantization fp8` (with the default `--precision fp16`) runs the q, k, v, o, gate, up and down projections of the 18 Gemma layers as FP8 GEMMs. No FP8 checkpoint exists for ColPali: each quantized projection is replaced before the export by an FP8 Quantize/Dequantize pair on its input and on its weight (one per-tensor weight scale, `max(abs(weight)) / 448`), TensorRT folds the weight into an FP8 constant, and nothing quantized is stored. The static per-tensor input scales were calibrated once with `calibrate_fp8_scales.py` (max of the absolute projection inputs over 64 pages and queries each of `vidore/infovqa_test_subsampled` and `vidore/arxivqa_test_subsampled`) and are read from `fp8_activation_scales.json`. The down projections of layers 7 and 17 have input scales more than 20x the median of their kind and stay FP16. The SigLIP tower, the projector, the embeddings and the output projection stay FP16, as in the public VLM recipes; FP8 in the SigLIP tower too lowered the document token cosine from 0.955 to 0.885 and nDCG@5 from 0.648 to 0.631 in a BF16 study. The default build is unchanged.

Measured as in the precision table (TensorRT 11.5, 200 DocVQA pages and queries, against the official FP32 model):

| Build | B200 document / query | B300 document / query | Prefix engine | Query / document token cosine (mean) | MaxSim score error (mean) | nDCG@5 |
|---|---|---|---|---|---|---|
| FP16 (default) | 13.1 / 1.7 ms | 14.2 / 1.6 ms | 4.7 GiB | 1.0000 / 0.988 to 0.991 | 0.25% | 0.646 |
| FP8 | 7.6 / 1.4 ms | 8.9 / 1.2 ms | 2.9 GiB | 0.997 / 0.982 | 1.2% | 0.641 to 0.649 |

FP8 is 1.6x (B300) to 1.7x (B200) faster per document and 1.25x to 1.28x per query, and the engines shrink from 5.5 to 3.7 GiB. The prefix-encoder plan has 88 (B200) and 106 (B300) FP8 GEMM layers. The FP8 E2E cases bound the relevance score error at 0.2 (revenue fixture, measured up to 0.11) and 0.4 (map fixture, measured up to 0.21); they fail with the activation scales multiplied by 0.1 or 0.3.
