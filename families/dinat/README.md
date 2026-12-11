# DiNAT image classification

Builds `shi-labs/dinat-tiny-in1k-224` for `image_to_class_scores`, returning all 1,000 ImageNet logits and semantic labels. The family owns every checkpoint tensor, convolutional patch/downsampling stages, exact GELU blocks, dilated neighborhood attention with relative biases, pooling, and classifier.

The production path is one FP32 TensorRT engine with native Pillow-compatible bicubic resizing and ImageNet normalization. It accepts contiguous float32 RGB images in [0,1], resizes the full image to 224×224, and rejects text, cache, batching, parallel, and quantized profiles. Neighborhood attention uses mathematical gathers and reductions; it has no custom GPU kernel or NATTEN runtime dependency.

Run the direct E2E with `PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest families/dinat/tests --e2e-model dinat -q`, setting `TRTMC_DINAT_MODEL_DIR`, `TRTMC_RUNTIME_ROOT`, and `TRTMC_BINARY`. The independent reference uses PyTorch 2.5.1, Transformers 4.45.2, and the unmodified NATTEN 0.15.1 CPU operators. Set `TRTMC_DINAT_REFERENCE_PYTHON` to that environment’s Python when the builder uses a newer PyTorch. All logits must match within 0.001, with cosine at least 0.99999. Separate kernel comparisons cover shifted borders and dilations, including the 56×56 dilation-eight stage.

CI prepares the isolated reference before running the tests. To use a
separately prepared reference interpreter for local tests, run:

```bash
python3 -m venv /tmp/dinat-reference
/tmp/dinat-reference/bin/pip install torch==2.5.1+cpu torchvision==0.20.1+cpu --index-url https://download.pytorch.org/whl/cpu
/tmp/dinat-reference/bin/pip install transformers==4.45.2 cmake ninja wheel
CUDA_VISIBLE_DEVICES= /tmp/dinat-reference/bin/pip install --no-build-isolation natten==0.15.1
export TRTMC_DINAT_REFERENCE_PYTHON=/tmp/dinat-reference/bin/python
```
