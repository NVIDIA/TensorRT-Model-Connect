# LeViT

This family builds `facebook/levit-128S` at revision
`46576b0c1bead4e89d89eb42e0a1ad4cb236fb20` for `image_to_class_scores`.
The strongly typed FP32 TensorRT graph owns the four-convolution stem,
Hardswish activations, spatial relative attention biases, attention subsampling,
and both classification heads. Returned logits average the classifier and
distillation heads, matching the teacher checkpoint's inference behavior.

Native preprocessing uses bicubic shortest-edge resize to 256, a 224×224
center crop, and the checkpoint's RGB normalization. Labels preserve class
order. The supported path reads `model.safetensors` and uses one image on one
GPU without quantization.

After setting `TRTMC_BINARY`, `TRTMC_RUNTIME_ROOT`, and `TRTMC_LEVIT_MODEL_DIR`, run:

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/levit/tests --e2e-model levit -q
```

The E2E test compares every averaged logit and label with the upstream
Transformers reference on nonsquare original and mirrored inputs.

Preprocessing accepts up to 16 million pixels in the source image, resized
image, and intermediate horizontal resize buffer.

New bundles declare their 16,000,000-pixel input budget in the optional `image_input_limits.json` section. The native CLI checks image headers before decoding when that section is present. It caps cumulative decoder allocations at 512 MiB. Use a seekable image file for this check. Rebuild an existing bundle to enable the CLI check.

## Quantization

The family builds FP32 only; FP8 and NVFP4 are not used and were not measured.
LeViT-128S has 7.8M parameters and needs about 0.3 GFLOP per 224x224 image; the
largest LeViT model config (LeViT-384) has 39M parameters and about 2.4 GFLOP.
The matrix multiplies are small (128 to 384 channels, 196 tokens or fewer after
the stem), so a batch-1 call is bound by kernel launches and the many small
operations (Hardswish, folded batch norm, attention biases, subsampling)
rather than by GEMM math. FP8 adds Quantize and Dequantize operations to this
small graph, and NVFP4 needs large GEMMs to pay off.
