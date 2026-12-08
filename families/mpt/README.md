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

## Quantization

FP8 and NVFP4 are not used, and no quantized engine was built or measured on
GPU for this family. The only checkpoint in the family is a random-weight test
model: one layer, `d_model` 128, two heads, about 6.7M parameters, of which
about 6.5M are the token embedding (vocabulary 50,432) and about 0.2M are in
the linear layers of the block. Random weights give no meaningful quality
metric (perplexity, accuracy or KL divergence against a trained model), so the
loss from FP8 or NVFP4 cannot be judged, and the block is too small for a speed
gain. Revisit if a trained MPT checkpoint is added to the family.
