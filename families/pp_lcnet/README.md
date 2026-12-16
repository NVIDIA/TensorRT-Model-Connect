# PP-LCNet document orientation

This family runs [PaddlePaddle/PP-LCNet_x1_0_doc_ori_safetensors](https://huggingface.co/PaddlePaddle/PP-LCNet_x1_0_doc_ori_safetensors) through `image_to_class_scores` using TensorRT FP32. Each request takes one RGB image and returns four logits in checkpoint order (0°, 90°, 180°, 270°).

The native pipeline resizes the shorter edge to 256 with antialiased bilinear interpolation, takes a 224 × 224 center crop, and reproduces the Transformers processor's normalization and channel order. The family supports the published four-class x1.0 topology.

```bash
python -m tensorrt_model_connect build PaddlePaddle/PP-LCNet_x1_0_doc_ori_safetensors \
  --revision b2716954d2e321dd4436400b37584fab641027ab --precision fp32 --output orientation.bundle
trtmc classify orientation.bundle --image document.png --task image_to_class_scores
```

The E2E cases compare publicly observable logits and labels against CPU
Transformers outputs retained in `tests/data/reference_logits.json`. The
reference environment uses Transformers 5.16.1, PyTorch 2.11.0,
Torchvision 0.26.0, and Pillow 13.0.0. Regenerate the reference with
`python -m families.pp_lcnet.tests.generate_reference --cache-dir <hugging-face-hub-cache>`.
