# CPM-Ant-10B

This family implements `text_continuation` for
[openbmb/cpm-ant-10b](https://huggingface.co/openbmb/cpm-ant-10b)
at revision `3b53c0f95f625de6ae676f9edf2cc65930f8b4b8`. It builds an
FP32 TensorRT engine for one GPU and one sequence at a time.

Tokenize the prefix with Transformers `CpmAntTokenizer` and supply the
unpadded IDs using the TextContinuation token input, or `--token-ids`
in the native CLI. Include the tokenizer's BOS token. The runtime inserts
the trained prompt and returns only the generated IDs and decoded text.
Generation is greedy and stops at EOS or `max_new_tokens`. Padding and
trained-prompt IDs are excluded from generated tokens.

The default capacity is 2,048 total positions, including the 32 trained
prompt tokens. For a prefix of length N and M requested new tokens,
the engine needs 32 + N + M - 1 positions. Set `max_sequence_length`
to reduce the cache footprint.
