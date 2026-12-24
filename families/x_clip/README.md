# X-CLIP Base Patch16 Zero Shot

This family scores candidate text against an ordered video clip using
[microsoft/xclip-base-patch16-zero-shot](https://huggingface.co/microsoft/xclip-base-patch16-zero-shot).
Use the `text_video_to_relevance` C or C++ Task API. Each result is a raw
float32 logit in candidate order. Apply softmax over the candidate list when
you need relative probabilities.

The TensorRT bundle (fp16 by default, `--precision fp32` for the fp32 engines) accepts exactly 32 caller-selected RGB frames and 1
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

## Precision

Both engines build in fp16 by default; `--precision fp32` builds the previous fp32
engines (TF32 off). In fp16 the layer norms take their statistics in fp32 and the
embedding normalisation, the cosine and the logit stay fp32. Batch 1, TensorRT 11.4,
one clip and one candidate (video engine plus one scoring run):

| GPU | fp32 ms | fp16 ms | fp16 vs fp32 | bundle MiB fp32 / fp16 |
|---|---|---|---|---|
| B200 | 28.583 | 2.648 | 10.8x | 747.8 / 394.8 |
| B300 | 27.379 | 2.537 | 10.8x | 747.8 / 394.8 |

Zero-shot on 100 held-out 32-frame camera pans over COCO validation images (2000 to
2099; 80 `a video of <class>` candidates): the fp16 engines pick the PyTorch fp32
candidate for every clip (78% are a class present in the image for both) with a
largest logit error of 0.04; no non-finite output on noise, black and white clips.

## FP8 quantization

`--quantization fp8` quantizes q/k/v/`out_proj`, `fc1` and `fc2` of the 12 image-tower
layers (32 frames of 197 tokens, most of the work) and of the 12 text-tower layers:
per-tensor FP8 weights (amax / 448, with a floor of 2^-24) made at build time and static
per-tensor activation scales from `fp8_activation_scales.json` (ModelOpt
`FP8_DEFAULT_CFG`, max calibration on 128 camera pans over COCO validation images 0 to
127 with 8 class candidates each; text layer 0 `mlp.fc2` stays fp16 as an outlier). The
cross-frame message projections, the integration transformer, the prompt generator,
embeddings, layer norms and attention matmuls stay fp16.

Batch 1, TensorRT 11.4 (fp16 is the default build):

| GPU | fp16 ms | FP8 ms | FP8 vs fp16 | bundle MiB fp16 / FP8 |
|---|---|---|---|---|
| B200 | 2.648 | 2.353 | 1.13x | 394.8 / 281.9 |
| B300 | 2.537 | 2.269 | 1.12x | 394.8 / 281.0 |

On the 100 held-out pans the FP8 engines pick the PyTorch candidate for 95% of the
clips (present-class accuracy 76% to 79% against 78%); mean logit error 0.22, largest
1.21 to 1.29 (logit scale about 100). No non-finite output.

### NVFP4

Not built: FP8 gives only 1.12x to 1.13x on the 6304-row image tower; the attention,
which stays fp16, takes much of the rest of the time.
