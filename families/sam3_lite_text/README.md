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
PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest families/sam3_lite_text/tests --e2e-model sam3_lite_text -q
```

Tests compare the native tokenizer, every checkpoint tensor, FP32 image/text/core
boundaries on a small model, checkpoint instance scores, boxes and mask IoU,
repeated requests, invalid requests, recovery and CLI output. They make no dataset
segmentation accuracy or performance claim. The car image is a family-local copy
of the repository's SAM3 image fixture.
