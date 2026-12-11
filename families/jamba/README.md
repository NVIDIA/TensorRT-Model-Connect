# Jamba

The `ai21labs/Jamba-tiny-dev` profile exposes `text_continuation` v1.0 through the public C11 and C++17 Task SDKs. Rebuild older `text_generation` bundles to use this Task. The CLI command remains `trtmc run`.

Supply one raw UTF-8 prefix or a sequence of token IDs to get greedy continuation tokens and their decoded text. A raw prefix can contain up to 256 KiB (262,144 bytes) before tokenization, matching the default HTTP prompt limit. Each request starts with fresh attention and Mamba state. The default output budget is the smaller of 16 tokens and the sequence capacity minus one slot for the prefix or fallback BOS. A continuation bundle requires at least two sequence slots. The input and requested output must fit the bundle's sequence capacity (128 tokens for the tested FP32 profile). The checkpoint supplies the default EOS token, which can be overridden with `eos_token_id`.

For deterministic completions, `top_k=1` uses argmax. The family accepts the default temperature of 1 and the serving convention of 0. The seed accepts the legacy signed 32-bit range, defaulting to -1. Greedy decoding chooses the same token for every seed.
