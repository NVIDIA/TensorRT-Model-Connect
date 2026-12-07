# Olmo Hybrid

[Olmo Hybrid 7B](https://huggingface.co/allenai/Olmo-Hybrid-7B) is available through the `text_continuation` task. The native TensorRT backend builds and runs the BF16 base checkpoint with batch size one on a single GPU. It accepts raw text or token IDs.

The engine uses one recurrent step for each prompt and generated token. Full-attention blocks use a fixed KV cache and NoPE. Linear-attention blocks carry BF16 convolution history and FP32 gated DeltaNet state across steps. The context size is a build option and defaults to 4,096. The prompt and requested new tokens must fit together.

The tokenizer uses the checkpoint's ByteLevel BPE and special-token table. Generation covers the tokenizer's 100,278 contiguous IDs. The checkpoint pads its embedding and output matrices to 100,352 rows. Unicode character tables are distributed under [the Unicode license](UNICODE_LICENSE.txt).

E2E uses the pinned checkpoint and the CI-prepared isolated Transformers 5.8.1 environment. Dependency setup runs before networking is disabled. The offline reference subprocess checks its imported version.
