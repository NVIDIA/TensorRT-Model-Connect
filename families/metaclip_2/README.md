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

## FP8 quantization study (not shipped)

`--quantization fp8` is not offered. No FP8 or NVFP4 checkpoint of MetaCLIP 2
exists, so the study quantized the pinned weights at build time (W8A8): one
weight scale per projection (`max(abs(weight)) / 448`; one per output row was
also tried) and one static activation scale per projection input (largest
input value / 448), fp16 Dequantize, on top of the fp16 default. The
activation scales were computed at build time from a float32 NumPy run of
both encoders over 48 generated images and 48 multilingual captions, so no
scale file would be needed; scales from 256 ImageNet validation images and
298 captions were no better. Candidates: `q_proj`, `k_proj`, `v_proj`,
`out_proj`, `fc1` and `fc2` of the 12 layers of both towers, and subsets.
`fc1` and `fc2` are always quantized together (an FP8 `fc1` + GELU feeding an
fp16 `fc2` gives non-finite output on TensorRT 11.5). The patch embedding,
the token and position tables, the layer norms, the attention matmuls and
the output projections stay fp16 or float32. The engine inspector shows FP8
weight and activation inputs for every quantized projection.

TensorRT 11.5, batch 1, CUDA graph, image and text engine together; quality
on the 500 images and 1000 prompts of the precision section, against the
Transformers FP32 model:

| Quantized projections | B200 | B300 | Plans | Same top class | Zero-shot top-1 | Mean logit error |
|---|---|---|---|---|---|---|
| none (fp16 default) | 0.61 to 0.62 ms | 0.62 ms | 746 MiB | 99.4 to 99.8% | 76.8 to 77.2% | 0.015 to 0.019 |
| all six, both towers (144) | 0.61 ms | 0.59 ms | 708 MiB | 87.6% | 74.4% | 0.82 |
| all but `out_proj`, both towers (120) | 0.59 ms | - | 711 MiB | 89.8% | 73.2% | 0.73 |
| all six, image tower only (72) | 0.61 ms | - | 727 MiB | 91.2% | 75.6% | 0.66 |
| all six, text tower only (72) | 0.63 ms | - | 727 MiB | 92.4% | 76.4% | 0.38 |
| `fc1`, `fc2`, both towers (48) | 0.58 ms | 0.55 ms | 721 MiB | 92.6% | 76.0% | 0.48 |
| `fc1`, `fc2`, both towers, without image layers 6 to 9 and text layers 0 and 1 (36), row scales | 0.60 ms | 0.57 ms | 727 MiB | 93.2 to 93.8% | 75.2 to 75.4% | 0.40 to 0.41 |
| `fc1`, `fc2`, image tower only (24), row scales | - | 0.59 ms | 735 MiB | 95.0% | 76.0% | 0.37 |
| `fc1`, `fc2`, image tower without layers 6 to 9 (16), row scales | 0.62 ms | 0.60 ms | 738 MiB | 95.6 to 96.4% | 76.4 to 76.8% | 0.31 to 0.32 |

"Row scales": one weight scale per output row. "Same top class": the image's
best prompt is the one the FP32 model picks. No variant had a non-finite
output. Row scales alone did not help (all six: 85.0%; `fc1`, `fc2`: 92.6%),
and smaller activation scales that clip the largest inputs made it worse
(x0.6: 86.2% for `fc1`, `fc2`).
An FP32 Dequantize (FP32 GEMM output, cast back to fp16) gave wrong
embeddings on TensorRT 11.5 (1.8% same top class) and was not pursued.

FP8 is not shipped. Speed passes the rule (at least 0.8x of the fp16
default) but gives little: 0.97x to 1.07x on B200 and up to 1.13x on B300,
because both encoders are short (197 and 77 tokens) at batch 1. The plans
shrink by 1% to 5% only, since the 901629 x 384 token embedding table is
most of them. The quality loss is not small for a relevance model: even the
lightest subset changes the top class of 4% to 5% of the images, against
under 1% for fp16. NVFP4 was not measured because FP8 is not shipped.

Run the checkpoint cases with:

```sh
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/metaclip_2/tests/test_e2e.py \
  --e2e-testcase metaclip-2-worldwide-s16,metaclip-2-worldwide-s16-fp16
```
