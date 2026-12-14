# ERNIE 4.5

The dense `baidu/ERNIE-4.5-0.3B-PT` checkpoint uses the `text_continuation`
v1.0 Task. Rebuild bundles with the legacy `text_generation` header.
The public C11 and C++17 APIs accept a raw UTF-8 prompt or checkpoint token
IDs. An empty prefix uses the checkpoint BOS token. The result owns both the
generated token IDs and decoded continuation. If generation reaches EOS, the
token IDs include EOS and the tokenizer omits special tokens from the text.

Raw UTF-8 prefixes are limited to 256 KiB before tokenization. The bundle’s token capacity still applies to both raw text and prepared token IDs.

The runtime runs one greedy request at a time. The default limit is 16 new
tokens. `max_new_tokens` overrides the limit, and `eos_token_id` overrides the
checkpoint EOS. The prompt and requested limit must fit the bundle's sequence
capacity. Both `auto` and `raw` generation modes use the same decoder.
The family builds a single-device FP32 engine.
