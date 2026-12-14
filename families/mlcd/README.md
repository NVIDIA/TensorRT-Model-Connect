# MLCD

Native FP32 pooled vision features for `DeepGlint-AI/mlcd-vit-bigG-patch14-336`
at revision `2ddb78b3b2e5c578aa9afbe1821d11ae3719d749`.

The single-image task is `image_to_pooled_features`. The graph owns the patch
convolution, class embedding, 48 pre-normalized transformer blocks, and
two-dimensional rotary positions, including the learned class-token angles.
It returns the final class row after the trained post-layer normalization,
with `pooling=cls` and `normalization=layer_norm`. It applies no projection or
L2 normalization and does not claim a text-aligned embedding space.

Preprocessing matches the checkpoint's CLIP processor: RGB, bicubic shortest
edge 336, center crop 336×336, 1/255 rescale, and the checkpoint mean/std.
Only the native image resolution, FP32, and one GPU are supported. FP16,
quantization, batching, and language/video options are rejected.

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
