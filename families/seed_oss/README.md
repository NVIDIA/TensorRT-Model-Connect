# Seed-OSS

The Seed-OSS family provides greedy `text_continuation` for the
[NousResearch/Hermes-4.3-36B](https://huggingface.co/NousResearch/Hermes-4.3-36B)
checkpoint. Build one BF16 sequence on a single TensorRT device with a fixed KV
capacity of up to 4,096 tokens, including the input prefix and generated
tokens. The task accepts raw text or token IDs. To use a chat conversation,
format it with the checkpoint's chat template before passing the prefix.

The decoder projections run as BF16 GEMMs with FP32 accumulation, the GEMM that
Transformers runs; the LM head, the norms, SwiGLU and attention keep FP32 arithmetic.
TensorRT 11.5, batch 1, 4,096-token cache, against the former FP32 projection GEMMs:

| GPU | Decode tok/s, 512-token context | Decode, 32-token context | 512-token prompt ms | Plan GiB |
|---|---|---|---|---|
| B200 | 39.5 / 53.5 (1.36x) | 41.5 / 57.5 (1.38x) | 540 / 163 (3.3x) | 93.2 / 68.8 |
| B300 | 44.2 / 59.4 (1.34x) | 46.8 / 64.9 (1.39x) | 423 / 155 (2.7x) | 93.2 / 68.8 |

Teacher-forced on 32 WikiText-2 test passages of 256 tokens against Transformers BF16, the
KL stays at 0.0004 (top-1 agreement 98.7%, perplexity 4.59 for both).
