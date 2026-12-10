# Arcee AFM-4.5B

The Arcee family serves `text_continuation` for
[arcee-ai/AFM-4.5B](https://huggingface.co/arcee-ai/AFM-4.5B) at revision
`e84d19711eca5817c1608cb344d931bf05c966dd`. Use a single TensorRT GPU and BF16
weights. The native runtime supports greedy continuation from text or token IDs
with a fixed KV cache. Text inputs use the checkpoint's ByteLevel BPE and BOS
template.

The builder owns bias-free grouped-query attention, YaRN rotary embeddings,
RMS normalization, and a squared-ReLU feed-forward network. Prefill works in
bounded chunks and the engine emits one vocabulary row per step.

The family E2E testcase uses the public C++ text continuation task and compares
the generated IDs and decoded text with the pinned Transformers reference.
