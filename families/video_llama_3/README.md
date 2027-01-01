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

## FP8 quantization study (not shipped)

No FP8 or NVFP4 checkpoint of VideoLLaMA3 exists on Hugging Face, so FP8 was
measured by quantizing the pinned checkpoint while the engine is built, on top
of the fp16 default: FP8 e4m3 weights with one scale per projection
(`max(abs(weight)) / 448`), static per-tensor input scales (`max(abs(input)) /
448`) from 64 seeded synthetic images run through a float32 PyTorch copy of the
vision tower, and fp16 Dequantize. The quality numbers compare the feature maps
of 500 ImageNet validation images with the float32 Transformers model (the
fp16 default: 3.2% on B200, 5.6% to 5.9% on B300).

TensorRT 11.5, batch 1, CUDA graph, 224 × 224 (fp16: 1.23 ms on B200, 1.20 ms
on B300, plan 798 MiB):

| Recipe (27 blocks) | B200 | B300 | Plan | Mean relative L2 (largest) | Mean cosine (smallest) |
|---|---|---|---|---|---|
| W8A8: q, k, v, out, fc1, fc2 | 1.16 ms (1.06x) | 1.10 ms (1.09x) | 409 MiB | 37% (75%) | 0.929 (0.72) |
| W8A8: fc1, fc2 | 1.15 ms (1.07x) | 1.12 ms (1.07x) | 545 MiB | 30% (67%) | 0.953 (0.77) |
| W8A8: q, k, v | 1.31 ms (0.94x) | 1.17 ms (1.02x) | 696 MiB | 23% (43%) | 0.973 (0.91) |
| W8A16: all six | 1.64 ms (0.75x) | 1.58 ms (0.76x) | 513 MiB | 20% (42%) | 0.978 (0.91) |
| W8A16: fc1, fc2 | 1.47 ms (0.84x) | 1.41 ms (0.85x) | 546 MiB | 16% (37%) | 0.986 (0.93) |
| W8A16: q, k, v | 1.24 ms (1.00x) | 1.20 ms (1.00x) | 696 / 798 MiB | 13% to 14% (32%) | 0.990 (0.95) |

FP8 is not offered. The only recipes faster than fp16 (W8A8, 2% to 9%) move
the features by 23% to 37%, 6 to 11 times the fp16 default and about twice the
deviation of the checkpoint's own bfloat16 (16.7%, see Precision); weight-only
FP8 keeps the error at 13% to 20%, still 4 to 6 times fp16, and is not faster
(on B300 TensorRT folds the q, k, v FP8 weights back to fp16). The error comes
from the tower amplifying 8-bit rounding anywhere, not from one layer: a
fake-quantization simulation that matches the engine within 0.2 points gives
36% with per-channel weight scales, 37% with SmoothQuant-style smoothing
(alpha 0.5 and 0.8), 32% with smoothing and the first and last block in fp16, and 23% with
only the attention output projections in W8A8. Activation scales from 256 real
ImageNet images instead of synthetic ones give the same 37%, and fp32
Dequantize does not change it. NVFP4 was not measured: it is lossier than FP8.
