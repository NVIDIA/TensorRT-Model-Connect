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

The bundle contains an FP32 vision tower and projector and an FP32 Qwen2
decoder compiled from the original safetensors (BF16 for GOT-OCR 2.0 and FP32
for PP-Chart2Table). The vision engine uses
a fixed 1024 × 1024 canvas. The family supports a single device, image, and
request per inference. The input fixture's provenance is in
[`ASSET_LICENSES.md`](../../ASSET_LICENSES.md).
