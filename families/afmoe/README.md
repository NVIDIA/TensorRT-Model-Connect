# AFMoE

The family supports the `text_continuation` Task with the native BF16
[Trinity-Mini checkpoint](https://huggingface.co/arcee-ai/Trinity-Mini). It uses
the serialized tokenizer's single-sequence template for UTF-8 input and accepts
token IDs for callers that apply their own chat template.

The bundle contains a TensorRT engine with separate prefill and decode profiles,
a fixed-capacity BF16 KV cache, and the ByteLevel BPE tokenizer. It supports one
sequence on one GPU and a combined prompt and generation budget of up to 4,096
tokens. The builder requires unquantized weights.

The manifest tests build the pinned checkpoint and compare native token IDs and
decoded continuation text against independent Transformers generation.

The builder preserves the checkpoint's license and any supplied notices in the
bundle. See [NOTICE](NOTICE) for the tokenizer split patterns' origin.
