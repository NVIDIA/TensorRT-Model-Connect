# PP-OCRv6 tiny text recognition

This family implements `images_text_to_text` for the
[PaddlePaddle PP-OCRv6 tiny recognition checkpoint](https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_rec_safetensors).
Pass one contiguous RGB crop of a text line in a user message with an empty
prompt. The native runtime accepts uint8 RGB or float32 RGB in [0, 1]. It
returns the recognized UTF-8 text and CTC character ids after removing blanks
and collapsing repeats. The FP32 TensorRT engine supports dynamic widths after
resizing to height 48 and padding short lines. Build and runtime use one GPU.

The premerge cases check the native text and token ids against the published
Transformers model and processor. Each case renders its own input image for
the test and records that file in the evidence report.
