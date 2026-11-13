# RAG-sequence provided-context answers

Supports `facebook/rag-sequence-nq` through `context_question_answering`. The initial profile uses the official provided-context path with one caller-supplied document (`n_docs=1`) and greedy decoding (`num_beams=1`). It does not retrieve a Wikipedia index or invoke the question encoder. The family owns document/question formatting, BART tokenization, complete encoder and decoder TensorRT graphs, and native answer generation.

Accepts one nonempty ASCII question and context, formatted with the checkpoint's empty-title/document separators, truncated and padded to 300 source tokens. It preserves the reference generation API's unmasked padding. The `max_new_tokens` config defaults to 16 and accepts 1–32, including generated special tokens. Output contains the exact generated token IDs and decoded answer. It uses FP32, no batching or parallel profile, and rejects KV-cache budgets; the native decoder evaluates each complete prefix.

Run `PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest families/rag/tests --e2e-model rag -q` with `TRTMC_RAG_MODEL_DIR`, `TRTMC_RUNTIME_ROOT`, and `TRTMC_BINARY` set. Both complete cases invoke the official `RagSequenceForGeneration.generate` path with matching document formatting, profile and generation controls. Exact token IDs and answer text are required.
