# LongT5 Scientific Simplification

The `longt5` family provides `conditional_text_generation` for
[pszemraj/long-t5-tglobal-base-sci-simplify](https://huggingface.co/pszemraj/long-t5-tglobal-base-sci-simplify).
It uses the published FP32 safetensors and tokenizer.

The runtime supports batch-one, single-GPU greedy decoding. The encoder
supports up to 4,096 input tokens including the tokenizer's EOS. The decoder
produces up to 1,024 tokens. Both limits also respect the requested
`max_sequence_length`. Text requests use the bundled Unigram tokenizer.
Token-ID requests supply the complete token sequence directly.

The encoder recomputes transient-global block aggregates at each layer and
projects the final hidden states into cross-attention keys and values once
per request. The decoder maintains a separate self-attention cache for each
layer. Generation uses the request's token cap and stops at EOS.
