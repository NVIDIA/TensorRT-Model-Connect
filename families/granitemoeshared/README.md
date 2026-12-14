# GraniteMoeShared text continuation

This family builds a single-GPU FP32 TensorRT bundle for
[ibm-research/moe-7b-1b-active-shared-experts](https://huggingface.co/ibm-research/moe-7b-1b-active-shared-experts).
It implements the `text_continuation` Task. Each decoder layer combines the
router-selected experts with an always-active shared SwiGLU branch. KV caching
supports token-by-token decoding and chunked prefill.

The bundle supports one request at a time and a configurable context capacity up
to the checkpoint's configured limit. The builder validates the Hugging Face
safetensors layout and the Digits plus ByteLevel BPE tokenizer. The tokenizer
omits some embedding rows. The decoder preserves those generated token IDs in the
result and skips them when constructing the text, matching the reference decoder.

The validation manifest pins the checkpoint revision. Its test compares the
native CLI's greedy tokens and text with an offline FP32 Transformers reference.
See [UNICODE_LICENSE.txt](UNICODE_LICENSE.txt) for the tokenizer's Unicode data.

The tokenizer's category tables use [Unicode 16.0.0 UnicodeData.txt](https://www.unicode.org/Public/16.0.0/ucd/UnicodeData.txt).
Regenerate them with `python families/granitemoeshared/tools/generate_unicode_tables.py UnicodeData.txt families/granitemoeshared/runtime/unicode_tables.h`.
