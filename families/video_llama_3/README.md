# VideoLLaMA3 projected image features

This family builds the image path of `lkhl/VideoLLaMA3-2B-Image-HF` at revision
`8694f8ccf5df92ac306ed46149e1e96cb319d90e` for
`image_to_spatial_features`, fp16 by default (see Precision), batch one, and one GPU.
It includes all 27 vision blocks, two-dimensional rotary positions,
tanh-GELU encoder MLPs, final LayerNorm, and the complete two-layer
exact-GELU multimodal projector. One image uses merge size one, so the
upstream pixel-unshuffle interpolation preserves the feature grid.

The native Task accepts 224x224 float32 RGB HWC images in `[0,1]`.
At this size the official dynamic image processor preserves dimensions,
uses a 16x16 patch grid, and normalizes RGB with mean/std 0.5.
The native runtime quantizes source pixels to uint8 before normalization.
The output is an `image_features` map of shape `1536 x 16 x 16`, stride 14,
with an identity source-to-processed transform. Other image dimensions,
video input, and language generation are outside this fixed-grid slice.

The direct test compares two images against the independent Transformers 5.2
`VideoLlama3Model.get_image_features` output and the published processor
defaults: the fp32 case at `atol=0.001`, `rtol=0.0001`, the fp16 case by cosine
and relative L2 error (see Precision). A CPU preprocessing test independently
unpacks the reference's patch layout and compares the native CHW binding.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/video_llama_3/tests --e2e-model video_llama_3 -q
```

Set `TRTMC_VIDEO_LLAMA_3_MODEL_DIR` to the pinned checkpoint directory,
`TRTMC_BINARY` to `trtmc`, and `TRTMC_RUNTIME_ROOT` to the native build directory.

## Precision

`--precision fp16` (the default) runs the projections, the rotary positions,
the attention, the encoder MLPs and the projector in float16 at builder
optimization level 3. The residual stream, the LayerNorm statistics and the
patch convolution stay float32, and the engine input and output are float32 at
every precision, so the runtime is unchanged. `--precision fp32` keeps the
float32 engine (TF32 off, optimization level 0).

The residual stream reaches about 1,100 on real images (last block) and the
largest projection output about 1,080, below the float16 range.

TensorRT 11.5, batch 1, CUDA graph, 224 × 224:

| GPU | fp32 | fp16 | Speedup |
|---|---|---|---|
| B200 | 9.34 ms | 1.23 ms | 7.6x |
| B300 | 8.97 ms | 1.20 ms | 7.5x |

The plan shrinks from 1590 to 798 MiB. This vision tower amplifies small
rounding differences: against the float32 Transformers reference on 500
ImageNet validation images, the fp16 features have mean cosine 0.9992 (B200) and
0.9976 (B300), smallest 0.98 and 0.93, and mean relative L2 error 3.2% and 5.6%
(largest 19% and 36%); no non-finite output. The Transformers model itself in
float16 has the same error (3.3%, largest 21%) and in bfloat16, the checkpoint
type, 16.7% (largest 61%). Keeping the attention, the last block or the
projector in float32 lowers the B200 error to 1.7% to 2.9% at up to 1.5x the
time and does not lower the B300 error. The fp16 E2E case gates cosine >= 0.995 and relative
L2 <= 0.12 (measured 0.018 to 0.055); the fp32 case keeps its tighter gate.
