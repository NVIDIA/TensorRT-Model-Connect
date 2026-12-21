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
FP32, batch size one, and tensor parallel size one. Quantization, alternate
image framing, and other UperNet backbones are outside this profile.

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
least 99%, measured 99.88% to 99.97%) against Transformers 5.3.0 in FP32. Landscape, portrait, repeated, empty, and nonfinite
requests exercise framing, reuse, rejection, and recovery. Pillow 13.0.0
pins the resampling behavior.
