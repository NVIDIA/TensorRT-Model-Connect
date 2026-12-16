# X-CLIP Base Patch16 Zero Shot

This family scores candidate text against an ordered video clip using
[microsoft/xclip-base-patch16-zero-shot](https://huggingface.co/microsoft/xclip-base-patch16-zero-shot).
Use the `text_video_to_relevance` C or C++ Task API. Each result is a raw
float32 logit in candidate order. Apply softmax over the candidate list when
you need relative probabilities.

The FP32 TensorRT bundle accepts exactly 32 caller-selected RGB frames and 1
to 256 candidate strings. Timestamps may accompany the frames. Frame
selection is the caller's responsibility. The family resizes the shortest
edge to 224 pixels, center crops and normalizes pixels. Float RGB data is
interpreted in [0, 1] and rounded to the nearest byte before resizing.
Candidates are truncated to the checkpoint's 77-token context. This profile
supports one clip per request.

The video graph computes cross-frame message attention, multiframe
integration and patch features once. The scoring graph reuses those outputs
for each candidate, applying the checkpoint's video-conditioned text prompts
before computing the scaled normalized dot product. See
[ASSET_LICENSES.md](../../ASSET_LICENSES.md) for the test photograph.
