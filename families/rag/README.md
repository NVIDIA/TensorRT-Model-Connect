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
