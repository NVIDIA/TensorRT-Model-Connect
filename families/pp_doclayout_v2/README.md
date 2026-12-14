# PP-DocLayoutV2

This family builds the PP-DocLayoutV2-L checkpoint into two FP32 TensorRT
engines. It supports single-image inference on one GPU. The detector processes a
fixed 800-by-800 input and maps boxes to the original image. The reading-order
engine predicts the order of the detected document regions.

| Task | Result |
| --- | --- |
| `document_layout` (default) | Classified boxes in predicted reading order through the existing `layout` command. V2 predicts rectangular regions, so the polygon lists are empty. |
| `image_to_boxes` | Classified boxes in descending confidence through the semantic SDK. This task only executes the detector. |

Both capabilities are available from the default bundle. The C/C++ SDK can
request `image_to_boxes` directly. To use the SDK-backed `detect` CLI command,
select `image_to_boxes` as the primary task when building the bundle.

```bash
python -m tensorrt_model_connect build PaddlePaddle/PP-DocLayoutV2_safetensors -o layout.bundle --precision fp32
trtmc layout layout.bundle --image document.png

python -m tensorrt_model_connect build PaddlePaddle/PP-DocLayoutV2_safetensors -o detection.bundle --task image_to_boxes --precision fp32
trtmc detect detection.bundle --image document.png
```

The model expects contiguous RGB float32 pixels normalized to [0, 1]. The
runtime accepts images up to 16,384 pixels per side and 64 Mi pixels in total.
The checkpoint vocabulary and reading-order category mapping are described in
its [model repository](https://huggingface.co/PaddlePaddle/PP-DocLayoutV2_safetensors).
The premerge manifests pin its revision and compare both tasks against official
Transformers inference on generated single- and two-column documents.
