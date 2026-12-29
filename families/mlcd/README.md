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
Only the native image resolution and one GPU are supported. Quantization,
batching, and language/video options are rejected.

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
