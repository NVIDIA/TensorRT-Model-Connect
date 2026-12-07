# SAM3 LiteText image segmentation

This family owns `vil-uob/sam3-litetext-s0`, revision
`b09766e54f5d2eba021119ec7feff13e74c0f8fc`, through
`ITextPromptedSegmentation` and `trtmc segment-prompted --prompt`.

The FP32 profile accepts one 1008×1008 RGB image and an English object label
containing ASCII letters and whitespace. Labels must fit 32 tokens including
BOS and EOS. The native CLIP byte BPE applies lowercase and whitespace splitting;
other characters are rejected. All image, MobileCLIP RepMixer, text attention,
DETR and mask math runs through TensorRT with FP32 tensors and TF32 disabled.
The family has no tracking session or custom CUDA helper kernels.

Results retain the processor's query order, use score threshold 0.3 and binary
mask threshold 0.5, and scale XYXY boxes to the input image. The native postprocess
applies sigmoid before bilinear mask resizing, matching the published processor.
Other input sizes, geometry prompts, batching, tracking, sharding and quantization
are outside this first profile.

```sh
trtmc segment-prompted model.bundle --image square-1008.png --prompt car
```

From the repository root, use a TensorRT and CUDA development environment.
Install the builder and reference dependencies, stage the pinned checkpoint,
and build the runtime and test consumers.

```sh
python3 -m pip install -r families/sam3_lite_text/requirements.txt \
  -r families/sam3_lite_text/tests/requirements.txt
hf download vil-uob/sam3-litetext-s0 --revision b09766e54f5d2eba021119ec7feff13e74c0f8fc
cmake -S . -B build -DTRTMC_BUILD_TESTS=ON -DTRTMC_BUILD_FAMILIES=sam3_lite_text
cmake --build build --target trtmc trtmc_backend_trt trtmc_model_sam3_lite_text \
  sam3_lite_text_e2e sam3_lite_text_tokenizer
TRTMC_NATIVE_BUILD_DIR="$PWD/build" TRTMC_RUNTIME_ROOT="$PWD/build" \
  TRTMC_BINARY="$PWD/build/trtmc" PYTHONPATH=core/builder:apps/benchmark:. \
  python3 -m pytest families/sam3_lite_text/tests --e2e-model sam3_lite_text -q
```

Tests compare the native tokenizer, every checkpoint tensor, FP32 image/text/core
boundaries on a small model, checkpoint instance scores, boxes and mask IoU,
repeated requests, invalid requests, recovery and CLI output. They make no dataset
segmentation accuracy or performance claim. The car image is a family-local copy
of the repository's SAM3 image fixture.
