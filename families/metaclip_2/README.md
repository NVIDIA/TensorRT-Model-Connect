# MetaCLIP 2

`facebook/metaclip-2-worldwide-s16` provides multilingual image–text relevance
through `text_image_to_relevance`. Each request returns a logit equal to the
checkpoint's learned scale times the cosine between its projected image and
text representations. Rank candidate descriptions by their logits.

Build with TensorRT at batch size one, in fp16 by default or in fp32. The
family loads the checkpoint's safetensors and XLM-R tokenizer and builds
separate vision and causal text engines. The native runtime applies square
bicubic RGB resize, pools the first EOS position, and calculates the scaled
cosine. Queries must be valid UTF-8 and can be up to 65,536 bytes. Longer
token sequences are truncated to the encoder's context length while preserving
EOS.

The checkpoint is available under its Hugging Face model card's terms.
The test photograph is documented in [ASSET_LICENSES.md](../../ASSET_LICENSES.md).

## Precision

The default precision is fp16: both encoders run in fp16, while the layer-norm
statistics, the pooled row and the output projections stay float32.
`--precision fp32` builds both engines in float32 with TF32 off. The engine
inputs and the embeddings are float32 in both precisions, so the runtime is
unchanged.

| GPU (TensorRT 11.5, batch 1, CUDA graph) | fp32 | fp16 | Speedup |
|---|---|---|---|
| B200, image + text engine | 2.19 ms | 0.61 to 0.62 ms | 3.5x to 3.6x |
| B300, image + text engine | 2.12 ms | 0.62 ms | 3.4x |

The two plans shrink from 1487 to 746 MiB (most of it is the token embedding
table). On 500 ImageNet validation images (`clip-benchmark/wds_imagenet1k`)
against the 1000 class prompts `a photo of a {class}.`, the fp16 logits stay
within 0.21 of the Transformers FP32 logits (mean error 0.015 to 0.019; the
learned logit scale is 100), the image and text embeddings have a cosine of
at least 0.9999 to the FP32 ones, there is no non-finite value, and the top
class is the same as with FP32 for 497 to 499 of 500 images; zero-shot top-1
accuracy is 76.8% with FP32 and 76.8% to 77.2% with fp16 (four fp16 builds,
two per GPU).

Run the checkpoint cases with:

```sh
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/metaclip_2/tests/test_e2e.py \
  --e2e-testcase metaclip-2-worldwide-s16,metaclip-2-worldwide-s16-fp16
```
