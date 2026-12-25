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

## Precision

The build is BF16. The decoder projections (query, key, value, attention output, up and down)
are BF16 GEMMs on the checkpoint's BF16 weights, with FP32 accumulation in the kernel, one BF16
rounding of the product and the bias added in FP32. The language head stays an FP32 GEMM whose
result is rounded to BF16 once, as before. The norms, the squared ReLU, the attention scores
and the softmax run in FP32; the residual stream and the KV cache are BF16 and the logits are
FP32.

TensorRT 11.5, default 8,192-row cache, one decode step after 128, 1,024 and 3,000 cached
tokens, one 64-token prefill chunk and one request of 100 prompt tokens and 64 new tokens,
against the earlier build with FP32 projection GEMMs at optimization level 1:

| GPU | Build | Decode 128 | Decode 1,024 | Decode 3,000 | Prefill 64 | Request | Plan |
|---|---|---|---|---|---|---|---|
| B200 | FP32 GEMMs | 7.80 ms | 9.48 ms | 15.08 ms | 32.66 ms | 580 ms | 28,971 MiB |
| B200 | BF16 GEMMs | 4.39 ms (1.78x) | 6.17 ms (1.54x) | 11.86 ms (1.27x) | 4.58 ms (7.1x) | 308 ms (1.88x) | 15,452 MiB |
| B300 | FP32 GEMMs | 7.49 ms | 9.15 ms | 14.72 ms | 26.61 ms | 559 ms | 28,971 MiB |
| B300 | BF16 GEMMs | 4.44 ms (1.69x) | 6.21 ms (1.47x) | 11.68 ms (1.26x) | 4.57 ms (5.8x) | 318 ms (1.76x) | 15,452 MiB |

Teacher forced over 12,288 next-token positions (24 WikiText-2 test and 24 CNN/DailyMail
validation windows of 256 tokens) against the Transformers FP32 model, the BF16-GEMM engine has
KL 2.1e-3, top-1 agreement 97.3% and perplexity 30.61 (FP32 30.53; FP32-GEMM engine KL 2.0e-3,
top-1 97.6%; Transformers BF16 KL 2.1e-3, top-1 97.5% to 97.6%). No logit is non-finite.
