# MLCD

Native pooled vision features for `DeepGlint-AI/mlcd-vit-bigG-patch14-336`
at revision `2ddb78b3b2e5c578aa9afbe1821d11ae3719d749`, fp16 by default (see
Precision).

The single-image task is `image_to_pooled_features`. The graph owns the patch
convolution, class embedding, 48 pre-normalized transformer blocks, and
two-dimensional rotary positions, including the learned class-token angles.
It returns the final class row after the trained post-layer normalization,
with `pooling=cls` and `normalization=layer_norm`. It applies no projection or
L2 normalization and does not claim a text-aligned embedding space.

Preprocessing matches the checkpoint's CLIP processor: RGB, bicubic shortest
edge 336, center crop 336×336, 1/255 rescale, and the checkpoint mean/std.
Only the native image resolution and one GPU are supported. Batching and
language/video options are rejected; FP8 is described under FP8 quantization.

Both safetensors shards and their index are required for the pinned checkpoint.
The loader verifies that tensor names match the index and that all indexed
tensors are present; a single `model.safetensors` file is also supported.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/mlcd/tests --e2e-model mlcd -q
```

Set `TRTMC_MLCD_MODEL_DIR`, `TRTMC_BINARY`, and `TRTMC_RUNTIME_ROOT` to the
pinned checkpoint, native CLI, and DSO directory. The E2E compares every pooled
feature with Transformers for a nonsquare image and its mirror. Unit tests pin
rotary axis order, class angles, processor semantics, and shard-index failures.

## Precision

`--precision fp16` (the default) runs the projections, the rotary embedding, the
attention and the GELU in float16. The residual stream, the layer-norm
statistics, the patch convolution and the class embedding stay float32, and the
engine input and output are float32 at every precision, so the runtime is
unchanged. `--precision fp32` keeps the float32 engine (TF32 off). Both use
builder optimization level 3.

The largest activation of the reference on 130 images is 51 (residual stream)
and 19 (a projection output), far below the float16 range.

TensorRT 11.5, batch 1, CUDA graph, 336 × 336:

| GPU | fp32 | fp16 | Speedup |
|---|---|---|---|
| B200 | 58.96 ms | 4.10 ms | 14.4x |
| B300 | 55.03 ms | 5.24 ms | 10.5x |

The plan shrinks from 7032 to 3530 MiB. Against the float32 Transformers
reference on 128 COCO val2017 images (not used anywhere else), the fp16 pooled
features have mean cosine 0.99999 and mean relative L2 error 0.2% (B200) to 0.4%
(B300), worst image 0.7%; no non-finite output. Leave-one-out 20-NN top-1 on
2,999 ImageNet validation images (the first 60 classes) with the pooled features
is 89.83% (B200) and 89.80% (B300), against 89.83% for the reference. The fp16
E2E case gates cosine >= 0.9998 and relative L2 <= 0.02 (measured 0.2% to
0.5%); the fp32 case keeps its tighter gate.

## FP8 quantization

`--quantization fp8` (with `--precision fp16`) quantizes the original
checkpoint at build time; no ModelOpt FP8 checkpoint exists for MLCD. The
query, key, value and output projections of the attention and `mlp.fc1` and
`mlp.fc2` of all 48 blocks get per-tensor FP8 weights (amax / 448) and static
per-tensor activation scales from `fp8_activation_scales.json` (ModelOpt
`FP8_DEFAULT_CFG`, max calibration over 512 COCO val2017 images;
`calibrate_fp8_scales.py` regenerates it). The patch convolution, the class
embedding, the norms, the rotary embedding, the GELU and the attention matmuls
stay fp16 or float32 as above. The default build stays unquantized.

TensorRT 11.5, batch 1, CUDA graph, 336 × 336; quality against the float32
Transformers reference on 128 COCO val2017 images that calibration did not see:

| Build | B200 | B300 | Plan | Cosine, mean / min | Relative L2, mean / max |
|---|---|---|---|---|---|
| fp16 (default) | 4.10 ms | 5.24 ms | 3530 MiB | 0.99999 / 0.99998 | 0.2% to 0.4% / 0.7% |
| FP8 | 3.10 ms (1.33x) | 2.89 ms (1.81x) | 1778 MiB | 0.9987 / 0.9980 | 5.0% / 6.3% |

Leave-one-out 20-NN top-1 on 2,999 ImageNet validation images (the first 60
classes) with the pooled features is 89.76% on both GPUs for FP8, against 89.83%
for the reference; 97% of the 10 nearest neighbours of each image stay the same.
No non-finite output. The plan inspector shows 336 FP8 layers. Leaving the first
two and the last four blocks unquantized lowers the error to 3.3% but gives up
12% of the speed gain (3.18 against 2.89 ms on B300), so every block is
quantized.

The FP8 E2E case gates cosine >= 0.995 and relative L2 <= 0.12 on its two
images (measured cosine 0.9987 and relative L2 5.1% on both GPUs); builds with
every activation scale multiplied by 0.1 or 0.3 fail it on both GPUs (cosine
0.04 and 0.82). NVFP4 was not built.
