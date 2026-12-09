# Jais 2 8B Chat

The TensorRT family serves `text_continuation` for
[inception42/Jais-2-8B-Chat](https://huggingface.co/inception42/Jais-2-8B-Chat).
It uses one GPU with BF16 weights and a fixed KV cache. Pass a text prefix
or token IDs to generate a greedy continuation. Text prefixes use the
checkpoint's ByteLevel BPE and BOS token. For chat, format the prefix using
the checkpoint's chat template before calling the task.

The decoder uses biased attention and MLP projections, affine LayerNorm,
full-width RoPE, and squared ReLU. It processes prefill in bounded chunks
and emits one vocabulary row per inference step.

The local E2E test uses the public text continuation SDK and compares
generated token IDs and decoded text with Transformers at the pinned revision.
