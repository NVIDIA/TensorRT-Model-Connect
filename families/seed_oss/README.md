# Seed-OSS

The Seed-OSS family provides greedy `text_continuation` for the
[NousResearch/Hermes-4.3-36B](https://huggingface.co/NousResearch/Hermes-4.3-36B)
checkpoint. Build one BF16 sequence on a single TensorRT device with a fixed KV
capacity of up to 4,096 tokens, including the input prefix and generated
tokens. The task accepts raw text or token IDs. To use a chat conversation,
format it with the checkpoint's chat template before passing the prefix.
