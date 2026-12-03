# LLaVA-OneVision Qwen2 0.5B

This family builds [llava-hf/llava-onevision-qwen2-0.5b-ov-hf](https://huggingface.co/llava-hf/llava-onevision-qwen2-0.5b-ov-hf)
for the `images_text_to_text` and `video_text_to_text` Tasks on the TensorRT backend.
A bundle built for either primary Task exposes both SDK entry points.

The bundle stores a SigLIP vision tower with the multimodal projector and a Qwen2
decoder with tied input and output embeddings. The FP16 graph widens reductions,
attention probabilities, gated MLP arithmetic and logits to FP32. The decoder
consumes image embeddings in bounded prefill chunks and generates with a compact
FP16 KV cache.

Image requests accept one or more HWC RGB, RGBA or grayscale images. The family
uses AnyRes tiling for a single image and square-padded base views for multiple
images, matching the checkpoint's processor. Video requests accept one video as
ordered frames. All supplied frames are pooled and used. Input media and generated
tokens must fit the configured context window. The family accepts uint8 or finite
float32 pixels in the SDK's documented range.

The input used by the image case is attributed in [ASSET_LICENSES.md](../../ASSET_LICENSES.md).
The video case creates its input frames in the test directory.
