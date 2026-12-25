# Helium

This family builds the [Helium-1 Preview 2B](https://huggingface.co/kyutai/helium-1-preview-2b) checkpoint for the `text_continuation` task on TensorRT. It supports BF16, one GPU, batch size one, and a fixed KV cache of up to 4,096 tokens.

Use raw text or token IDs as a prefix and set `max_new_tokens` for greedy continuation. The model is a multilingual base decoder. Text inputs use the checkpoint's Unigram tokenizer and BOS template. Token-ID inputs are used as supplied. Output ends at EOS or the token limit.

The checkpoint is licensed under CC BY 4.0 and is obtained separately.

## Precision

The build is BF16. The decoder projections (query, key, value, attention output, gate, up and
down) are BF16 GEMMs on the checkpoint's BF16 weights, with FP32 accumulation in the kernel and
one BF16 rounding of each result. The language head, the norms, the SwiGLU product, the
attention scores and the softmax run in FP32; the KV cache is BF16 and the logits are FP32.

TensorRT 11.5, 4,096-row cache, one decode step after 128, 1,024 and 3,000 cached tokens, one
64-token prefill chunk and one request of 100 prompt tokens and 64 new tokens, against the
earlier build with FP32 projection GEMMs at optimization level 1:

| GPU | Build | Decode 128 | Decode 1,024 | Decode 3,000 | Prefill 64 | Request | Plan |
|---|---|---|---|---|---|---|---|
| B200 | FP32 GEMMs | 2.69 ms | 3.84 ms | 6.96 ms | 6.45 ms | 200 ms | 6,868 MiB |
| B200 | BF16 GEMMs | 2.16 ms (1.25x) | 3.34 ms (1.15x) | 6.47 ms (1.08x) | 2.46 ms (2.6x) | 158 ms (1.27x) | 4,395 MiB |
| B300 | FP32 GEMMs | 2.65 ms | 3.79 ms | 6.86 ms | 6.03 ms | 207 ms | 6,868 MiB |
| B300 | BF16 GEMMs | 1.94 ms (1.37x) | 3.10 ms (1.22x) | 6.15 ms (1.12x) | 2.18 ms (2.8x) | 152 ms (1.36x) | 4,393 MiB |

Teacher forced over 12,288 next-token positions (24 WikiText-2 test and 24 CNN/DailyMail
validation windows of 256 tokens) against the Transformers FP32 model, the BF16-GEMM engine
has KL 1.2e-4, top-1 agreement 99.4% to 99.5% and perplexity 9.808 to 9.809 (FP32 9.807;
FP32-GEMM engine KL 1.0e-4, top-1 99.5%; Transformers BF16 KL 2.8e-4, top-1 98.7%). No logit is
non-finite.
