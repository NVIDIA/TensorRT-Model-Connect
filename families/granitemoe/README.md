# GraniteMoE

This family implements the `text_continuation` Task for
[Granite-3.1-3B-A800M-Instruct](https://huggingface.co/ibm-granite/granite-3.1-3b-a800m-instruct).
It accepts a formatted text prefix or token IDs. For conversational prompts, render the
checkpoint's chat template before passing the prefix to the task.

Build a single-GPU TensorRT bundle with BF16 storage (default) or FP32 storage. The bundle
uses a dual-profile decoder with chunked prefill and an append-only KV cache. The build's
`max_sequence_length` bounds the combined prompt and generated sequence. The reference tests
pin the checkpoint and compare the CLI continuation with greedy Transformers generation.

A BF16 build runs the q, k, v and o projections, the expert projections and the output head
as BF16 GEMMs with FP32 accumulation, as Transformers BF16 does. The router, the attention
scores and weighted sums, RoPE and the norms stay FP32. An FP32 build runs every product in FP32.

The byte-level tokenizer uses Unicode 16.0.0 general categories from the
[Unicode Character Database](https://www.unicode.org/Public/16.0.0/ucd/UnicodeData.txt).
The generator is `tools/generate_unicode_tables.py`. See `UNICODE_LICENSE.txt`.
