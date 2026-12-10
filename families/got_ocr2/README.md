# GOT-OCR 2.0

The initial TensorRT variant serves plain full-page OCR for
[stepfun-ai/GOT-OCR-2.0-hf](https://huggingface.co/stepfun-ai/GOT-OCR-2.0-hf)
through the `images_text_to_text` Task. Send a single RGB image in a user
message with empty text. The runtime uses the checkpoint's plain OCR prompt
and greedy generation with a request-local sequence cache. Set
`max_new_tokens` to bound the continuation.

The bundle contains an FP32 vision tower and projector and an FP32 Qwen2
decoder compiled from the original BF16 safetensors. The vision engine uses
a fixed 1024 × 1024 canvas. The family supports a single device, image, and
request per inference. The input fixture's provenance is in
[`ASSET_LICENSES.md`](../../ASSET_LICENSES.md).
