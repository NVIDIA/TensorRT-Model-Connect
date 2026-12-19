# VaultGemma

This family implements the `text_continuation` task for
[google/vaultgemma-1b](https://huggingface.co/google/vaultgemma-1b).
It builds a single-GPU TensorRT engine in BF16 with batch size one and a maximum
context of 1,024 tokens. The runtime supports greedy continuation from text or
from VaultGemma token IDs. Text prefixes receive the tokenizer's BOS token.
