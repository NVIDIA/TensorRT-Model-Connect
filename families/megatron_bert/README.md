# Megatron-BERT

This family builds an FP32, single-device TensorRT encoder for
[UFNLP/gatortron-base](https://huggingface.co/UFNLP/gatortron-base). It uses the
checkpoint's WordPiece tokenizer, bidirectional attention, pre-LayerNorm blocks
and final normalization. It exposes `TextToTokenFeatures` through the SDK,
returning the last hidden state of each input token, and the legacy `encoding`
interface returns the unnormalized CLS row.

Text requests add CLS and SEP and truncate from the right to the engine window.
A request that supplies token IDs uses the IDs as given. The model accepts one
sequence of up to 512 tokens for GatorTron-Base. Padding rows are excluded from
the result. The builder uses the original, locally cached PyTorch checkpoint
and vocabulary without changing either file.

Run the pinned premerge case with
`pytest families/megatron_bert/tests/test_e2e.py --e2e-testcase gatortron-base`
in the native runtime environment. It checks every token and feature row against
Transformers AutoModel. The native WordPiece implementation uses Unicode data
distributed under [runtime/UNICODE-LICENSE.txt](runtime/UNICODE-LICENSE.txt).
