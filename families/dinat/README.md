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

## Quantization

FP8 and NVFP4 are not used, and no quantized engine was built or measured on
GPU for this family. The family builds fp32 only, and the FP8 recipes in this
repository run on an fp16 graph, so an fp16 build would come first.

- DiNAT tiny has about 28M weights (about 110 MB in fp32, about 0.015 ms to
  read at about 8 TB/s). At batch 1 the engine is not bound by weight reads.
- The GEMMs are small: 3136 tokens at width 64 (3 layers), 784 at width 128
  (4 layers), 196 at width 256 (18 layers) and 49 at width 512 (5 layers),
  about 4.3 GFLOPs per image. The only convolutions are the strided 3 x 3
  convolutions of the patch embedding (two) and of the three downsampling
  layers.
- Neighborhood attention (7 x 7 window, dilations up to 8) is built from
  gathers and reductions, not from matrix multiplies, so FP8 does not change
  it. With the layer norms, GELU and relative-bias gathers it takes a large
  part of the engine time.
- The closest measured precedent is `timm_swin`: FP8 is 1.02x to 1.07x faster
  than fp16 for Swin tiny, small and base (TensorRT 11.4, batch 1). DiNAT tiny
  has the same size as Swin tiny but less of its time in GEMMs.
- NVFP4: 4-bit linear weights could save at most the weight-read time, which
  is already about 15 microseconds, and TensorRT has no FP4 convolution.
