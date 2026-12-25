# UperNet Swin Small

This family implements `openmmlab/upernet-swin-small` revision
`bbf0728d41ee1595c6add925c233c5780a26c126` through the native `ISegmentation`
Task. It returns ADE20K class IDs at the original image dimensions.

The TensorRT graph owns the four Swin stages, shifted-window masks,
relative position biases, adaptive pyramid pooling, BatchNorm inference,
top-down feature pyramid, classifier, and bilinear logit upsampling. The
training-only auxiliary head does not contribute to inference logits.
The native runtime owns Pillow-compatible bilinear RGB preprocessing and
original-size bilinear interpolation followed by argmax. Input pixels are
interleaved RGB floats in `[0, 1]`; normalization and the checkpoint's fixed
512 by 512 resize happen inside the family. Requests reuse the loaded engine.

The qualified profile uses TensorRT 11.4, an SM100 GPU, FP16 (the default) or
FP32, batch size one, and tensor parallel size one. FP8 is described below.
Alternate image framing and other UperNet backbones are outside this profile.

## Precision

`--precision fp16` is the default. The Swin stages and the decode head run in
float16; layer-norm statistics stay in float32 and the engine input and logits
stay float32. `--precision fp32` builds the checkpoint's own precision with
TF32 off.

Measured with TensorRT 11.5, batch 1, 512 by 512 engine input (median of the
engine time, no pre- or post-processing). Quality: 300 ADE20K validation
images, argmax class maps against Transformers float32.

| Item | FP32 | FP16 (default) |
|---|---|---|
| Latency, B200 / B300 | 11.18 / 10.62 ms | 1.82 / 1.72 ms (6.1x / 6.2x) |
| Plan size | 398 MiB | 164 MiB |
| Pixels equal to Transformers FP32 | 100% | 99.95% |
| ADE20K mIoU (Transformers FP32: 0.4358) | 0.4358 | 0.4361 |
| Non-finite outputs | 0 | 0 |

The FP16 build takes about 4 minutes instead of 1.

## FP8 quantization

`--quantization fp8` (with `--precision fp16`) builds an FP8 engine for this
checkpoint; the default stays unquantized (`--quantization none`). No FP8 or
NVFP4 UperNet checkpoint exists, so the build quantizes the original weights
on the fly and never stores FP8 weights:

| Choice | Decision |
|---|---|
| Quantized (131 layers) | per Swin block `attention.self.query`, `key`, `value`, `intermediate.dense`, `output.dense`; the three patch-merging `downsample.reduction`; the dense decode-head convolutions `lateral_convs.N.conv`, `bottleneck.conv`, `fpn_convs.N.conv`, `fpn_bottleneck.conv` |
| fp16 | patch embedding, layer norms, window attention, attention output projection, pyramid-pooling 1x1 convolutions (maps of at most 6x6), batch norms, classifier |
| Weight scale | `max(abs) / 448` per linear, per output channel for convolutions, at build time |
| Activation scale | static per tensor; ModelOpt `FP8_DEFAULT_CFG` (max) over 128 ADE20K validation images, in `fp8_activation_scales.json` per model config; no outlier (20x the median of its kind) |
| Graph | `input -> Quantize -> Dequantize(fp16) -> MatMul / Convolution`, FP8 weight -> `Dequantize(fp16)`; no non-finite value, fp32 Dequantize not needed |
| Refused | `fp32` precision, other methods, an already quantized checkpoint, a model config without scales |

TensorRT 11.5, batch 1, 512x512 (median engine time). Quality: 300 held-out
ADE20K validation images, argmax against Transformers FP32 and the ADE20K
labels (Transformers FP32 mIoU 0.4515 on this set).

| Item | FP16 (default) | FP8 |
|---|---|---|
| Latency B200 / B300 | 1.81 / 1.69 ms | 1.67 / 1.53 ms (1.08x / 1.10x) |
| Plan size B200 / B300 | 164 / 166 MiB | 95 / 93 MiB (-42% / -44%) |
| Pixels equal to Transformers FP32 (B200 and B300) | 99.95% | 98.87% |
| ADE20K mIoU B200 / B300 | 0.4515 / 0.4517 | 0.4519 / 0.4519 |
| Non-finite outputs | 0 | 0 |

The plan holds 171 layers with FP8 tensors. With the activation scales
multiplied by 0.1 or 0.3 the build still runs but only 27% or 92% of the
pixels stay equal (mIoU 0.008 or 0.442); the FP8 E2E case fails both.
The Swin linears alone give 1.09x on B300 at 99.0% equal pixels, the
convolutions alone 1.04x at 99.7%. NVFP4 was not tried: it cannot run the
convolutions and the Swin-S GEMMs are small at batch 1.

To support another checkpoint, run
`python -m families.upernet.calibrate_fp8_scales` (see its help); it adds the
model config's table to `fp8_activation_scales.json`.

Install the family requirements and `tests/requirements.txt`, build
`trtmc_model_upernet` and `upernet_e2e`, and set `TRTMC_RUNTIME_ROOT` to the
native build directory. Set `TRTMC_UPERNET_MODEL_DIR` to the pinned checkpoint.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python3 -m tools.model_ci validate
PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest \
  families/upernet/tests --e2e-model upernet -q
```

The selected E2E checks every stage of a small upstream model at FP32
absolute and relative tolerance `5e-5`, then checks the real checkpoint's
native preprocessing (`2e-6` absolute), full logits (FP32: `1e-3` absolute and
`1e-4` relative; FP16: `0.5` absolute and `0.05` relative, measured largest
error 0.16), and original-size mask agreement (FP32: at least 99.9%; FP16: at
least 99%, measured 99.88% to 99.97%) against Transformers 5.3.0 in FP32.
The FP8 case allows `3.0` absolute and `0.3` relative logit error (measured
largest 2.10) and at least 98% mask agreement (measured 99.26% to 99.46%). Landscape, portrait, repeated, empty, and nonfinite
requests exercise framing, reuse, rejection, and recovery. Pillow 13.0.0
pins the resampling behavior.
