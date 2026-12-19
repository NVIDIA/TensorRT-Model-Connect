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

## Quantization

FP8 and NVFP4 are not used; the build accepts only FP32 and rejects
quantization. This was not measured on GPU for this family. The FP8 recipes in
this repository run on an fp16 graph, so an fp16 build would come first.

- The checkpoint has 5.63M weights (about 23 MB in fp32, about 3 microseconds
  to read at about 8 TB/s); the builder folds the parallel branches of each
  reparameterizable convolution into one convolution, which leaves fewer. The
  engine is not bound by weight reads.
- A 48 x 320 crop takes about 0.65 GMAC in the PP-LCNetV3 (scale 0.95)
  backbone: 0.60 GMAC in 1 x 1 pointwise convolutions and 0.05 GMAC depthwise.
  The widest crop (3200) takes about ten times that. The recognition head is
  small: two transformer blocks of width 120 and a 120 to 838 CTC classifier
  over one row of positions. The time goes to many small convolution,
  activation and attention kernels, not to GEMM math that FP8 would speed up.
- NVFP4: TensorRT has no FP4 convolution, and the only linear layers are the
  width-120 head layers above.
