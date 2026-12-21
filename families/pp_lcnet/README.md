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

## Quantization

FP8 and NVFP4 are not used; the build accepts only FP32 and rejects
quantization. This was not measured on GPU for this family. The FP8 recipes in
this repository run on an fp16 graph, so an fp16 build would come first.

- The checkpoint has 1.69M weights (about 6.8 MB in fp32, under 1 microsecond to
  read at about 8 TB/s), so at batch 1 the engine is not bound by weight reads.
- One 224 x 224 image takes about 0.15 GMAC: 0.136 GMAC in the 1 x 1 pointwise
  convolutions (at most 512 channels) and 0.013 GMAC in the depthwise
  convolutions; the final 512 to 1280 convolution and the head run on one
  pooled pixel. The time goes to many small convolution, hard-swish and
  squeeze-excitation kernels, not to GEMM math that FP8 would speed up.
- The closest measured precedent is `timm_resnet`: FP8 is 1.07x to 1.12x
  faster than fp16 for ResNet-50 (about 4.1 GMAC, 27 times this model) at
  batch 1 (TensorRT 11.4).
- NVFP4: TensorRT has no FP4 convolution, and this model has no GEMM besides
  the four-class head.
