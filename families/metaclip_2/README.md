# MetaCLIP 2

`facebook/metaclip-2-worldwide-s16` provides multilingual image–text relevance
through `text_image_to_relevance`. Each request returns a logit equal to the
checkpoint's learned scale times the cosine between its projected image and
text representations. Rank candidate descriptions by their logits.

Build with TensorRT in FP32, at batch size one. The family loads the
checkpoint's safetensors and XLM-R tokenizer and builds separate vision and
causal text engines. The native runtime applies square bicubic RGB resize,
pools the first EOS position, and calculates the scaled cosine. Queries must
be valid UTF-8 and can be up to 65,536 bytes. Longer token sequences are
truncated to the encoder's context length while preserving EOS.

The checkpoint is available under its Hugging Face model card's terms.
The test photograph is documented in [ASSET_LICENSES.md](../../ASSET_LICENSES.md).

Run the checkpoint case with:

```sh
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/metaclip_2/tests/test_e2e.py --e2e-testcase metaclip-2-worldwide-s16
```
