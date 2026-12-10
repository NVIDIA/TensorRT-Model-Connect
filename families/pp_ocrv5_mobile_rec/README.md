# Latin PP-OCRv5 mobile recognition

This family builds the
[PaddlePaddle Latin PP-OCRv5 mobile checkpoint](https://huggingface.co/PaddlePaddle/latin_PP-OCRv5_mobile_rec_safetensors)
as a strongly typed FP32 TensorRT bundle. It supports one RGB text-line crop per
request. The default `images_text_to_text` task returns a CTC transcription and
the retained class IDs. Send exactly one image in a user message with an empty
prompt. The `image_to_token_features` task returns the PP-LCNetV3 spatial
features as a row of visual tokens, excluding cells wholly in the right pad.
Token boxes describe grid cells in normalized input coordinates.

The processor scales the input to height 48, caps width at 3200 and right-pads
narrow crops to width 320. Images are contiguous HWC RGB in UInt8 or normalized
Float32 format. See `ASSET_LICENSES.md` for the test images.

The family tests compare both tasks with an unfused CPU PyTorch reference.
