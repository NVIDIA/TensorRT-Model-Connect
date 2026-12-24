# BEiT document classification

This family runs [DiT Base fine-tuned on RVL-CDIP](https://huggingface.co/microsoft/dit-base-finetuned-rvlcdip)
with the `image_to_class_scores` Task and the TensorRT backend. It takes one
RGB document image and returns the 16 named RVL-CDIP class logits in checkpoint
order. The encoder uses the trained 224×224 patch grid, LayerScale, and mean
pooling over the patch tokens.

Install the family requirements in your build environment. Build and classify
a document with the shared CLI:

```sh
trtmc build microsoft/dit-base-finetuned-rvlcdip -o dit-base-rvlcdip.bundle
trtmc classify dit-base-rvlcdip.bundle --image document.png
```

## Precision

The default precision is fp16: the encoder runs in fp16, while the patch
convolution, the layer-norm statistics, the patch-token mean, the pooler layer
norm and the classifier stay float32. `--precision fp32` builds the whole graph
in float32 with TF32 off. The engine input and the logits are float32 in both
precisions, so the runtime is unchanged.

| GPU (TensorRT 11.5, batch 1, CUDA graph) | fp32 | fp16 | Speedup |
|---|---|---|---|
| B200 | 2.07 ms | 0.418 ms | 4.96x |
| B300 | 2.00 ms | 0.473 ms | 4.22x |

The plan shrinks from 328 to 166 MiB. On 400 RVL-CDIP test documents (the
`test` split of `jordyvl/rvl_cdip_100_examples_per_class`) the fp16 engine
predicts the same class as the Transformers FP32 model on 400 of 400 (accuracy
95.5% for both), with a mean largest logit error of 0.006 (at most 0.29) and no
non-finite output. The largest residual-stream value on these documents is
3.0e+03, 22x below the fp16 limit.

The self-attention uses rank-4 `[1, heads, tokens, head_dim]` operands. With
rank-3 operands the fp16 engine agrees with the reference on only 17 of 100
documents on TensorRT 11.5. On the first 100 of them, an fp16 patch
convolution raised the largest logit error from 0.04 to 0.35, so the
convolution stays float32 (about 4% of the call).

The fixture licenses are listed in [ASSET_LICENSES.md](../../ASSET_LICENSES.md).

## FP8 quantization

`--quantization fp8` (with the default fp16 precision) quantizes the original
checkpoint at build time. Query, key, value, the attention output,
`intermediate.dense` and `output.dense` of all 12 layers (72 projections) get
per-tensor FP8 weights (amax / 448) and static activation scales from
`fp8_activation_scales.json`. The scales were calibrated once with
`calibrate_fp8_scales.py` (largest input of each projection over the 400
documents of the `validation` split, divided by 448); FP8 weights are never
stored. Dequantize and the GEMMs run in fp16; the patch convolution,
embeddings, layer norms, attention matmuls, LayerScale, pooler and classifier
are not quantized. FP8 with `--precision fp32` raises, and so does a checkpoint
without calibrated scales.

TensorRT 11.5, batch 1, CUDA graph (the family builds one image per request):

| Build | B200 | B300 | Plan |
|---|---|---|---|
| fp16 (default) | 0.418 ms | 0.473 ms | 166 MiB |
| fp16 + FP8 | 0.428 ms (0.98x) | 0.406 ms (1.16x) | 87 MiB |

On the 400 RVL-CDIP `test` documents (not used for calibration) the FP8 engine
predicts the same class as the Transformers FP32 model on 397 of 400 (accuracy
95.25% against 95.5%), mean KL 0.0023, mean largest logit error 0.085 (at most
0.90), and no non-finite output. Leaving the attention output projection in
fp16 was not better (395 of 400, 0.96x and 1.15x, 93 MiB).
