# ERNIE 4.5 VL Mixture of Experts

This family builds the original
[baidu/ERNIE-4.5-VL-28B-A3B-Thinking](https://huggingface.co/baidu/ERNIE-4.5-VL-28B-A3B-Thinking)
layout for the `images_text_to_text` and `video_text_to_text` Tasks.

The TensorRT profile uses unquantized BF16 on one GPU. It keeps both expert banks
in the decoder plans and the input embedding table on the host. The default
context budget is 4,096 tokens, including media and generated tokens. The
processor limits each frame to 4,096 vision patches.

The runtime accepts one user turn and an optional text-only system message.
Image parts accept contiguous RGB, RGBA or grayscale pixels. Video parts accept
predecoded frames in presentation order, with at most 32 input frames per part.
The temporal resampler pairs adjacent frames and repeats the final frame for an
odd count. Generation is greedy. `max_new_tokens` defaults to 128 and
`thinking_mode` defaults to true.

The native CLI accepts repeatable PNG or JPEG frames in presentation order.

```sh
trtmc ernie4_5_vl_moe video-to-text model.bundle --frame frame-0.png --frame frame-1.png --prompt "What moves?"
```

The family tests use the pinned checkpoint manifests and compare generated
token IDs with the Transformers reference. The evidence report keeps the OCR
image and the ordered frame files passed to the video CLI.
