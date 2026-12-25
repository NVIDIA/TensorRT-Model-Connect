# GOT-OCR 2.0

The initial TensorRT variant serves plain full-page OCR for
[stepfun-ai/GOT-OCR-2.0-hf](https://huggingface.co/stepfun-ai/GOT-OCR-2.0-hf)
through the `images_text_to_text` Task. The same Task converts a chart image
to table text with
[PaddlePaddle/PP-Chart2Table_safetensors](https://huggingface.co/PaddlePaddle/PP-Chart2Table_safetensors).
The selected checkpoint determines the internal instruction and stop tokens. Send a single RGB image in a user
message with empty text. The runtime uses the checkpoint's image-only prompt
and greedy generation with a request-local sequence cache. Set
`max_new_tokens` to bound the continuation.

The bundle contains a vision tower and projector and a Qwen2 decoder compiled
from the original safetensors (BF16 for GOT-OCR 2.0 and FP32 for
PP-Chart2Table), in fp16 by default or FP32 with `--precision fp32`. The vision
engine uses a fixed 1024 × 1024 canvas. The family supports a single device, image, and
request per inference. The input fixture's provenance is in
[`ASSET_LICENSES.md`](../../ASSET_LICENSES.md).

## Precision

`--precision fp16` (the default) runs the projections, convolutions, attention, MLP activations and the LM head in
fp16. The residual stream, the norm statistics, RoPE, the relative position terms and every engine input and output
(image features, logits and the key/value cache) stay FP32, so the runtime and the bundle interface are the same as
for `--precision fp32`.

Measured with TensorRT 11.5 (request = vision engine, prefill and 256 decoder steps; GOT-OCR 2.0 on 24 OCRBench
document pages, PP-Chart2Table on 16 ChartQA charts; quality against Transformers FP32, teacher-forced):

| GPU | Model | FP32 request | fp16 request | KL mean | Top-1 |
|---|---|---|---|---|---|
| B200 | GOT-OCR 2.0 | 1603 ms | 553 ms (2.9x) | 8.7e-5 | 99.8% |
| B300 | GOT-OCR 2.0 | 1604 ms | 621 ms (2.6x) | 1.1e-4 | 99.9% |
| B200 | PP-Chart2Table | 1612 ms | 553 ms (2.9x) | 1.0e-5 | 99.9% |
| B300 | PP-Chart2Table | 1600 ms | 628 ms (2.5x) | 1.9e-5 | 99.9% |

The fp16 plans are half the size (vision 380 -> 205 MiB, decoder 1780 -> 896 MiB). The E2E cases check that the fp16
bundles give exactly the greedy tokens of Transformers FP32 on the fixtures.

## Quantization

`--quantization fp8` (with `--precision fp16`) quantizes the original checkpoint while the engine is built: the q, k, v,
gate, up and down projections of the 24 decoder layers (144 projections) run as FP8 (e4m3) GEMMs with a per-tensor
weight scale `amax / 448` and a static per-tensor activation scale from `fp8_activation_scales.json`. The vision tower,
the projector, the attention output projection, the embedding table and the LM head stay fp16. The default stays
`--quantization none`. The scales were calibrated with `calibrate_scales.py` (FP32 Transformers, max of |input| over
greedy generations): GOT-OCR 2.0 on 64 OCRBench document pages, PP-Chart2Table on 40 ChartQA test charts (the ChartQA
images are used only to compute the scales; no image is stored). Other checkpoints are refused.

Measured with TensorRT 11.5 on held-out pages and charts (same setup as above):

| GPU | Model | fp16 request | FP8 request | KL mean | Top-1 | Text CER vs Transformers |
|---|---|---|---|---|---|---|
| B200 | GOT-OCR 2.0 | 553 ms | 540 ms (1.02x) | 3.5e-3 | 99.3% | 12.0% (fp16 4.8%) |
| B300 | GOT-OCR 2.0 | 638 ms | 604 ms (1.06x) | 3.3e-3 | 99.3% | 10.6% (fp16 2.6%) |
| B200 | PP-Chart2Table | 553 ms | 530 ms (1.04x) | 8.7e-4 | 99.3% | 1.4% (fp16 0.8%) |
| B300 | PP-Chart2Table | 628 ms | 600 ms (1.05x) | 1.2e-3 | 99.3% | 1.3% (fp16 0.1%) |

The decoder plan shrinks from 896 to 628 MiB (-30%). No non-finite logit. On full pages a near tie can change the rest
of a 256-token greedy transcript, which raises the character error rate against the Transformers text; the OCRBench
answer is still found in 16 of 24 pages, as with Transformers FP32 and fp16. FP8 in the vision tower gave no measurable
gain (3.70 vs 3.85 ms) and is not used. The FP8 E2E cases accept a near-tie token change, check the visible text and
bound the teacher-forced KL against Transformers FP32.
