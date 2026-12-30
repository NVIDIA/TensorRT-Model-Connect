# ColUltraVBERT

`athrael-soju/ColUltraVBERT` supplies image-document relevance through `text_image_to_relevance`. The TensorRT path includes SigLIP, the normalized pixel-shuffle connector, all 24 UltraBERT layers with their distinct full/sliding attention and rotary positions, the 768-dimensional Dense head, token normalization, and native MaxSim scoring.

The initial profile accepts one square UInt8 RGB document with side 1–4096 and one ASCII query of at most 8192 input bytes and 512 processed tokens. The publisher’s tile cap selects 2560 pixels for square images: 25 local tiles and one global tile, each 512 pixels. All 1734 document tokens and ten query augmentation tokens participate in scoring. Image placeholders in query text are rejected. The output is one floating-point relevance score obtained by summing the maximum token similarity for each query token.

Build with `trtmc build CHECKPOINT --family colultravbert --task text_image_to_relevance --output model.bundle` (FP16 by default, `--precision fp32` for the FP32 plans, `--quantization fp8` for FP8 UltraBERT projections). Install `requirements.txt` for build and reference dependencies. Production inference uses the family DSO and public SDK.

Configure a native build with `cmake -S . -B BUILD_DIR -DTRTMC_BUILD_TESTS=ON`, then run `cmake --build BUILD_DIR --target test_colultravbert_sdk_cpp trtmc_model_colultravbert trtmc_backend_trt`. Set `TRTMC_NATIVE_BUILD_DIR` to the directory containing the test executable and `TRTMC_RUNTIME_ROOT` to the directory containing both `libtrtmc_model_colultravbert.so` and `libtrtmc_backend_trt.so`. Cache checkpoint revision `486d2f2f1cf9b1cb23b250b0a04dc43a38971e80` in the Hugging Face cache. If you set `TRTMC_COLULTRAVBERT_MODEL_DIR`, use that cached snapshot. Run `pytest families/colultravbert/tests --e2e-model colultravbert`. The pinned SentenceTransformers reference uses the publisher’s audited configuration, model, and processor code. The tests compare two document and query pairs and every preprocessed image pixel.

## Precision

The default build runs SigLIP, the connector, UltraBERT and the Dense head in FP16; the plan inputs and outputs, the attention softmax, the RMS norms and the final token normalization stay FP32 (the published weights are BF16; FP16 tracks the FP32 reference more closely than BF16 here). `--precision fp32` builds the previous FP32 plans with TF32 off. Measured with TensorRT 11.5 on one request (26 tiles, the 1734-token document and a 20-token query) and on 100 DocVQA pages (`vidore/docvqa_test_subsampled`, padded to squares) scored against the FP32 publisher model:

| Build | Request B200 | Request B300 | Plans | Document token cosine (mean) | nDCG@5 | Same top page as FP32 reference |
|---|---|---|---|---|---|---|
| FP32 | 169.8 ms | 141.5 ms | 949 MiB | 0.99997 | 0.601 | 1.00 |
| FP16 (default) | 11.7 ms (14.5x) | 10.7 ms (13.2x) | 494 MiB | 0.9996 | 0.601 | 0.99 to 1.00 |

The FP16 E2E cases bound the relevance score error at 0.1 (measured up to 0.014); the FP32 cases keep 0.01.

## FP8 quantization

`--quantization fp8` (with the default fp16 precision) quantizes the original checkpoint at build time. The query, key, value, output, gate, up and down projections of the 24 UltraBERT layers get per-tensor FP8 weights (amax / 448) and static activation scales from `fp8_activation_scales.json`; layer 14's down projection stays FP16 (its calibrated input range is more than 20 times the median of the other down projections). The scales were calibrated once with `calibrate_fp8_scales.py` (largest input of each projection over 64 InfoVQA and 64 ArxivQA pages, divided by 448); FP8 weights are never stored. SigLIP, the connector, the embeddings, the norms, the attention products and the Dense head are not quantized. FP8 with `--precision fp32` raises, and so does a model config without calibrated scales. Measured with TensorRT 11.5 as in the table above:

| Build | Request B200 | Request B300 | Plans | Document token cosine (mean) | nDCG@5 | Same top page as FP32 reference |
|---|---|---|---|---|---|---|
| FP16 (default) | 11.7 ms | 10.7 ms | 494 MiB | 0.9996 | 0.601 | 0.99 to 1.00 |
| FP8 | 11.4 ms (1.03x) | 10.3 ms (1.04x) | 388 MiB | 0.982 | 0.603 / 0.599 | 0.91 / 0.94 |

Quantizing the SigLIP projections as well runs at 9.4 ms / 8.7 ms (1.25x) but drops the document token cosine to 0.940, so it is not used. The FP8 E2E cases bound the relevance score error at 0.5 (revenue) and 0.6 (landmarks), measured up to 0.21 and 0.28; with all activation scales multiplied by 0.1 or 0.3 both cases fail on B200 and B300.
