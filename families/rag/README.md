# RAG-sequence provided-context answers

Supports `facebook/rag-sequence-nq` through `context_question_answering`. The initial profile uses the official provided-context path with one caller-supplied document (`n_docs=1`) and greedy decoding (`num_beams=1`). It does not retrieve a Wikipedia index or invoke the question encoder. The family owns document/question formatting, BART tokenization, complete encoder and decoder TensorRT graphs, and native answer generation.

Accepts one nonempty ASCII question and context, formatted with the checkpoint's empty-title/document separators, truncated and padded to 300 source tokens. It preserves the reference generation API's unmasked padding. The `max_new_tokens` config defaults to 16 and accepts 1–32, including generated special tokens. Output contains the exact generated token IDs and decoded answer. It builds in FP16 by default (`--precision fp32` keeps the FP32 engines, see "Precision"), uses no batching or parallel profile, and rejects KV-cache budgets; the native decoder evaluates each complete prefix.

Run `PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest families/rag/tests --e2e-model rag -q` with `TRTMC_RAG_MODEL_DIR`, `TRTMC_RUNTIME_ROOT`, and `TRTMC_BINARY` set. The FP32 and FP16 manifests each have two premerge cases. Every case invokes the official `RagSequenceForGeneration.generate` path with matching document formatting, profile and generation controls. Exact token IDs and answer text are required.

## Precision

The default build computes the BART encoder and decoder in FP16 (attention masks use the FP16 minimum). The engines still read FP32 encoder states and write FP32 logits, so the native runtime and the bundle layout do not change. `--precision fp32` builds the previous FP32 engines (TF32 off). BF16 was measured and is less accurate than FP16 (80.5% same answers on B300) and slower.

TensorRT 11.5, one answer through the native runtime (`trtmc run`, runtime prefill plus decode time, median of 5 rounds, mean over 10 questions), and engine times:

| Build | Request B200 / B300 | Encoder B200 / B300 | Decoder step B200 / B300 | Bundle |
|---|---|---|---|---|
| fp32 | 23.3 / 22.1 ms | 3.18 / 3.11 ms | 2.50 / 2.51 ms | 1751 MiB |
| fp16 (default) | 13.2 / 14.7 ms (1.76x / 1.50x) | 0.49 / 0.54 ms | 0.63 / 0.62 ms | 977 MiB |

Quality on 200 SQuAD v1.1 development questions (ASCII, one per paragraph) against the Transformers FP32 model with the same greedy loop, three FP16 builds per GPU: the FP16 engine gives the same answer on 94.5% to 97% (B200) and 90% to 92.5% (B300) of the questions, the same next token under teacher forcing on 98.1% to 99.4% of the steps, mean KL 2.0e-4 to 6.4e-4, and no non-finite logit. Transformers FP16 itself gives 96.5% and 1.3e-4; on B300 the extra difference comes from the FP16 encoder engine (FP16 decoder alone: 97.5%). Exact match against the SQuAD reference answers is 2% for FP32 and FP16 alike: this checkpoint with unmasked 300-token padding answers SQuAD poorly, so agreement with the FP32 model is the measure.

## FP8 quantization study (not shipped)

FP8 on top of the FP16 default was measured with TensorRT 11.5 on B200 and B300 and is not shipped: no FP8 subset keeps the answers, and the best speed gain is about 0.1 ms per engine call.

Setup: self-quantized from the checkpoint weights (no published FP8 or NVFP4 checkpoint exists for this model), per-tensor FP8 weights (`amax / 448`), static per-tensor activation scales (`amax / 448`, maximum over 128 SQuAD v1.1 development questions answered greedily, so the decoder sees decode-time inputs), FP8 Quantize and Dequantize in front of the linear layers in the ONNX graph, FP16 Dequantize. The output head stays FP16. Quality is measured on 200 other questions against the Transformers FP32 model: the share of equal answers and the mean KL of the next-token distribution under teacher forcing. No activation scale is above 20x the median of its projection kind, so there is no outlier layer to leave out.

| FP8 linears | Encoder B200 / B300 | Decoder step B200 / B300 | Plans | Same answer B200 / B300 | Mean KL B200 / B300 |
|---|---|---|---|---|---|
| none (FP16) | 0.49 / 0.54 ms | 0.63 / 0.62 ms | 976 MiB | 97% / 92.5% | 2.0e-4 / 6.4e-4 |
| all (192) | 0.42 / 0.41 ms | 0.56 / 0.61 ms | 643 MiB | 30% / 30% | 0.155 / 0.155 |
| encoder (72) | 0.42 / 0.41 ms | 0.62 / 0.62 ms | 833 MiB | 31.5% / 32.5% | 0.143 / 0.143 |
| decoder (120) | 0.47 / 0.54 ms | 0.56 / 0.61 ms | 786 MiB | 71.5% / 73% | 0.017 / 0.014 |
| decoder cross-attention keys and values (24) | 0.48 / 0.56 ms | 0.63 / 0.64 ms | 952 MiB | 89.5% / 85% | 1.4e-3 / 1.8e-3 |

The FP8 plans run FP8 GEMMs (plan inspector) and no logit is non-finite. The decoder step is not GEMM-bound (FP8 decoder weights save at most 0.07 ms per step on B200 and nothing on B300), so FP8 saves at most about 0.4 ms of GPU time in a request of 13.2 ms (B200) and 14.7 ms (B300).

The loss is in the numbers, not in TensorRT: the same recipe simulated in PyTorch FP32 (fake-quantized weights and activations) gives 28% equal answers and mean KL 0.158 with all linears, 32% and 0.143 with the encoder only. FP8 weights alone give KL 0.101, FP8 activations alone 0.090, and per-output-channel weight scales do not help (0.146). NVFP4 was not measured: it is lossier than FP8.
