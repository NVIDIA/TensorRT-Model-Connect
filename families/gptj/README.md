# GPT-J

The family builds EleutherAI GPT-J as a single TensorRT decoder with a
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

## Precision

The default build is fp16 (`--precision fp16`); `bf16` and `fp32` are also
accepted. In fp16 the weights, the projections, the rotary positions, GELU and
the language head run in fp16. The residual stream, the layer norms, the
attention scores and softmax, the KV cache and the logits stay float32, so the
runtime is the same for every precision.

TensorRT 11.5, one decode step at 128 cached rows (256-row cache):

| Build | B200 | B300 | Plan |
|---|---|---|---|
| fp32 | 5.75 ms | 5.69 ms | 23,084 MiB |
| fp16 | 3.55 ms (1.62x) | 3.45 ms (1.65x) | 11,544 MiB |

Against the FP32 Transformers model on 4,096 next-token positions of WikiText-2
test text, fp16 has KL 1.0e-5 (B200) and 1.6e-5 (B300), top-1 agreement 99.7% to
99.8% and perplexity 14.020 / 14.018 against 14.020; no output is non-finite.
bf16 is as fast (3.49 / 3.62 ms) but less exact (KL 3.5e-4, top-1 97.5%).
The fp16 E2E case bounds every generated token at 1.0 logit below the FP32
model's top logit.
