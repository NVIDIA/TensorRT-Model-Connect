# HyperCLOVAX continuous image features

This family implements the complete continuous vision component of
`naver-hyperclovax/HyperCLOVAX-SEED-Think-32B` at revision
`3c2b6338613c4e5ede30788d868363125a262934`: all 32 Qwen2.5-style vision
blocks, windowed attention with global stages 7/15/23/31, two-dimensional
rotary positions, RMS normalization, biased SwiGLU layers, the 2x2 patch
merger and its exact-GELU MLP, and the checkpoint's final linear projector.
The component split follows the official OmniServe continuous encoder.

The `image_to_spatial_features` Task accepts one native 224x224 RGB image
and returns a 5120x8x8 `image_features` map with stride 28 in FP32. The
engine is built in fp16 by default (see Precision).
The published Qwen2VL image processor preserves this source geometry,
normalizes RGB with its CLIP statistics, repeats the image along the
patch embedding's temporal axis, and packs 2x2 groups before windowing.
The native runtime rejects other source geometries. The language decoder,
text generation, arbitrary image resizing and video are outside this slice.

The direct native Task test compares two generated images and a licensed
vehicle photograph with the independent,
unmodified Transformers 5.2 `Qwen2_5_VisionTransformerPretrainedModel`
and `torch.nn.Linear` projector, loading the exact pinned checkpoint
subsets strictly. The fp32 case compares the output feature maps at
`atol=0.001` and `rtol=0.0001`; the fp16 case bounds the cosine and the
relative L2 error of each map (see Precision).

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/hyperclovax_vision/tests --e2e-model hyperclovax_vision -q
```

Set `TRTMC_HYPERCLOVAX_VISION_MODEL_DIR`, `TRTMC_BINARY` and
`TRTMC_RUNTIME_ROOT` to the local checkpoint and native runtime build.

## Precision

`--precision fp16` (the default) runs the attention and feed-forward
projections, the rotary positions, the attention, the merger and the
projector in float16. The patch projection, the residual stream and the RMS
normalization statistics stay float32, and the engine input and output are
float32 at every precision, so the runtime is unchanged. `--precision fp32`
keeps the float32 engine (TF32 off). Both use builder optimization level 3.

The residual stream reaches about 49,000 on real images (the reason it stays
float32), and the feed-forward down projection of blocks 17 and 31 writes
values up to about 10,000 and 49,000. In fp16 the down projection is
therefore taken with its weight scaled by 1/16 and rescaled in float32, so
its float16 output stays far below the float16 limit. The query is scaled
before the score product.

TensorRT 11.5, one 224x224 image, engine time with a CUDA graph:

| GPU | fp32 | fp16 | Speedup |
|---|---|---|---|
| B200 | 9.60 to 9.61 ms | 1.47 to 1.49 ms | 6.4x to 6.5x |
| B300 | 9.27 ms | 1.45 to 1.47 ms | 6.3x to 6.4x |

The plan shrinks from 2729 to 1369 MiB. Against the float32 Transformers
reference on 500 ImageNet validation images (center crop 224x224), the fp16
feature maps have mean cosine 0.9999 (smallest 0.9964) and mean relative L2
error 0.7% to 1.2% (largest 8.5%), the same as the Transformers
model run in float16 (0.9%, largest 8.3%) and well below the model run in
bfloat16, the checkpoint dtype (5.5%, largest 20%). A few of the 64 output
tokens of some images are unstable in the model itself (pixel noise of 0.001
moves one of them to cosine 0.84 in float32); they set the largest error. No
output is non-finite.

The fp16 E2E case gates cosine >= 0.9995 and relative L2 <= 0.03 on each of
its three images (measured 0.0042 to 0.0080); the fp32 case keeps its tighter
gate.
