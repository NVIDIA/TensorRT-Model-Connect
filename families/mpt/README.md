# MPT text continuation

[The tiny random MPT checkpoint](https://huggingface.co/echarlaix/tiny-mpt-random-remote-code)
supports greedy text continuation from a UTF-8 prefix or token IDs. The random weights are for
decoder validation. The FP32 TensorRT engine recomputes the prefix at each step. The build's
sequence length bounds the input and generated tokens together. The default continuation uses
up to 32 tokens within the remaining context. Local builds that include MPT require the ICU
development headers and libraries.

The builder reads the legacy state dictionary with the restricted PyTorch 2.10+ weights loader.
The reference tests load the same pinned checkpoint into the stock Transformers MPT class.

The native tokenizer uses ICU with Unicode 9 canonical composition and Unicode 16 general categories for
the ByteLevel split. See [the Unicode Character Database](https://www.unicode.org/Public/16.0.0/ucd/UnicodeData.txt)
and the bundled Unicode license.
