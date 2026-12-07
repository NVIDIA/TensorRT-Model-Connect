# LLaVA-OneVision Qwen2 0.5B

This family builds [llava-hf/llava-onevision-qwen2-0.5b-ov-hf](https://huggingface.co/llava-hf/llava-onevision-qwen2-0.5b-ov-hf)
for the `images_text_to_text` and `video_text_to_text` Tasks on the TensorRT backend.
A bundle built for either primary Task exposes both SDK entry points.

The bundle stores a SigLIP vision tower with the multimodal projector and a Qwen2
decoder with tied input and output embeddings. The FP16 graph widens reductions,
attention probabilities, gated MLP arithmetic and logits to FP32. The decoder
consumes image embeddings in bounded prefill chunks and generates with a compact
FP16 KV cache.

The SigLIP, projector and decoder projections run as FP16 GEMMs with FP32
accumulation, like the Transformers FP16 model; a bias is added in FP32, and the
tied vocabulary projection (the logits) stays an FP32 GEMM. Compared with FP32
GEMMs for every projection (TF32 off), a request (one COCO image, "Describe this
image in one sentence.", about 27 generated tokens, TensorRT 11.4) is 1.30x
faster on B200 (379 -> 291 ms) and 1.35x faster on B300 (360 -> 267 ms), a
decode step takes 5.8 ms instead of 7.5 ms (B200) and 5.4 ms instead of 7.3 ms
(B300), and the bundle shrinks from 3682 to 2242 MiB. On 40 held-out COCO
images the Transformers FP32 model, forced through the generated tokens, agrees
with 99.7% (B200) and 99.8% (B300) of them, and 200 yes/no object questions give
99.0% accuracy, the same as the Transformers FP32 model. A full 128-row chunk
over a full 4096-row cache with inputs up to 128x the embedding scale gives no
non-finite value.

Image requests accept one or more HWC RGB, RGBA or grayscale images. The family
uses AnyRes tiling for a single image and square-padded base views for multiple
images, matching the checkpoint's processor. Video requests accept one video as
ordered frames. All supplied frames are pooled and used. Input media and generated
tokens must fit the configured context window. The family accepts uint8 or finite
float32 pixels in the SDK's documented range.

The input used by the image case is attributed in [ASSET_LICENSES.md](../../ASSET_LICENSES.md).
The video case creates its input frames in the test directory.
