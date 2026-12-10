# GPT-J

The FP32 family builds EleutherAI GPT-J as a single TensorRT decoder with a
family-owned byte-level BPE tokenizer. The `text_continuation` v1.0 Task accepts
raw UTF-8 or checkpoint token IDs and returns the generated suffix and decoded
text. Empty prefixes start with the checkpoint BOS. The default output budget
is 16 tokens. A negative EOS override selects the checkpoint EOS. Decoding is
greedy and has no chat template. Valid temperature, top-p, min-p and seed
settings keep the original argmax scores when top-k is one. Earlier `text_generation` bundles and their
native generation interface remain usable.

The `EleutherAI/gpt-j-6b` profile uses a 128-position cache. It checks partial
rotary embeddings and the complete greedy continuations from two distinct
prompts plus a repeat against the original FP32 Transformers checkpoint. The
public C11 and C++17 clients compare every returned ID and the decoded text.
