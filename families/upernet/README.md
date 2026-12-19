# UperNet Swin Small

This family implements `openmmlab/upernet-swin-small` revision
`bbf0728d41ee1595c6add925c233c5780a26c126` through the native `ISegmentation`
Task. It returns ADE20K class IDs at the original image dimensions.

The FP32 TensorRT graph owns the four Swin stages, shifted-window masks,
relative position biases, adaptive pyramid pooling, BatchNorm inference,
top-down feature pyramid, classifier, and bilinear logit upsampling. The
training-only auxiliary head does not contribute to inference logits.
The native runtime owns Pillow-compatible bilinear RGB preprocessing and
original-size bilinear interpolation followed by argmax. Input pixels are
interleaved RGB floats in `[0, 1]`; normalization and the checkpoint's fixed
512 by 512 resize happen inside the family. Requests reuse the loaded engine.

The qualified profile uses TensorRT 11.4, an SM100 GPU, FP32, batch size one,
and tensor parallel size one. Quantization, alternate image framing, and
other UperNet backbones are outside this profile.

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
native preprocessing (`2e-6` absolute), full logits (`1e-3` absolute and
`1e-4` relative), and at least 99.9% original-size mask agreement against
Transformers 5.3.0. Landscape, portrait, repeated, empty, and nonfinite
requests exercise framing, reuse, rejection, and recovery. Pillow 13.0.0
pins the resampling behavior.
