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
