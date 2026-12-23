# PP-DocLayoutV2

This family builds the PP-DocLayoutV2-L checkpoint into two TensorRT engines: the
detector in fp16 by default (`--precision fp32` keeps the FP32 detector) and the
reading-order engine in FP32. It supports single-image inference on one GPU. The
detector processes a fixed 800-by-800 input and maps boxes to the original image. The
reading-order engine predicts the order of the detected document regions.

| Task | Result |
| --- | --- |
| `document_layout` (default) | Classified boxes in predicted reading order through the existing `layout` command. V2 predicts rectangular regions, so the polygon lists are empty. |
| `image_to_boxes` | Classified boxes in descending confidence through the semantic SDK. This task only executes the detector. |

Both capabilities are available from the default bundle. The C/C++ SDK can
request `image_to_boxes` directly. To use the SDK-backed `detect` CLI command,
select `image_to_boxes` as the primary task when building the bundle.

```bash
python -m tensorrt_model_connect build PaddlePaddle/PP-DocLayoutV2_safetensors -o layout.bundle
trtmc layout layout.bundle --image document.png

python -m tensorrt_model_connect build PaddlePaddle/PP-DocLayoutV2_safetensors -o detection.bundle --task image_to_boxes
trtmc detect detection.bundle --image document.png
```

The model expects contiguous RGB float32 pixels normalized to [0, 1]. The
runtime accepts images up to 16,384 pixels per side and 64 Mi pixels in total.
The checkpoint vocabulary and reading-order category mapping are described in
its [model repository](https://huggingface.co/PaddlePaddle/PP-DocLayoutV2_safetensors).
The premerge manifests pin its revision and compare both tasks against official
Transformers inference on generated single- and two-column documents.

## Precision

fp16 is the default for the detector. Its HGNetV2 backbone and the encoder convolutions
run in fp16; the encoder transformer layer (with its layer norms) and the whole decoder
(query selection, deformable attention, box refinement) stay FP32, so the detector
outputs and the reading-order engine are unchanged. The largest convolution output on
ordinary documents is about 650, far inside the fp16 range. The engine inputs and outputs
are FP32 in both precisions, so the runtime is unchanged.

TensorRT 11.5, optimization level 2 (unchanged), medians of 200 runs; 48 synthetic
documents (1 to 3 columns, titles, paragraphs, tables, figures, captions, headers and
footers; 760 reference regions), with the detector outputs passed through the
Transformers 5.20.0 FP32 reading-order head and post-processing and compared with the
FP32 model. Request time is the wall time of one synchronous call (inputs to the GPU,
engine, outputs to the host):

| Item | FP32 | fp16 (default) |
|---|---|---|
| B200 detector engine eager / CUDA graph / request | 7.08 / 6.90 / 7.21 ms | 2.67 to 2.75 / 2.50 to 2.58 / 2.80 to 2.87 ms |
| B300 detector engine eager / CUDA graph / request | 6.84 / 6.67 / 6.96 ms | 2.57 to 2.67 / 2.43 to 2.52 / 2.70 to 2.86 ms |
| B200 / B300 reading-order engine request (FP32 in both) | 1.10 / 1.05 ms | 1.10 / 1.05 ms |
| Detector plan size | 149.6 to 149.7 MiB | 82.1 to 82.3 MiB |
| Regions found (same class, IoU >= 0.5) / extra | 760 of 760 / 0 | 760 of 760 / 0 |
| Smallest IoU / largest score error of the found regions | 0.999 / 7e-4 | 0.997 / 0.004 |
| Documents with identical ordered regions (class, IoU >= 0.9, score within 0.02) | 48 of 48 | 46 to 47 of 48 |
| Non-finite outputs | 0 | 0 |

The fp16 detector build takes about 2 to 3.5 minutes (FP32: under 1 minute). The fp16
E2E cases (`pp-doclayout-v2-boxes-fp16`, `pp-doclayout-v2-layout-fp16`) use the FP32
bounds (equal region count and classes, box IoU at least 0.90, score error at most 0.02).
