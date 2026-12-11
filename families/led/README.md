# LED

`allenai/led-base-16384` uses the `conditional_text_generation` v1.0 Task. Rebuild older
`text_generation` bundles. The C11 and header-only C++17 clients accept a UTF-8
document or its already-tokenized source IDs, including source special tokens.
Only target tokens are returned. The encoder gives global attention to the
first source token and uses its local attention windows for the others.

The qualified FP32, batch-one profile uses 1024 source positions. Source and
decoder capacities are enforced independently. Raw UTF-8 input is limited to
128 bytes per source position before tokenization (131,072 bytes for the
1024-position profile). This includes whitespace around special tokens. The
encoded input, including source special tokens, must fit the source positions.
Prepared IDs use the same position limit. The Task advertises the smaller of
16 and the decoder capacity as its default generation budget. The family
accepts an EOS override and an optional forced first target token. Each call
starts fresh encoder and decoder state. Greedy decoding is deterministic.
