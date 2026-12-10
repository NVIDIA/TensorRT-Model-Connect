# MaskFormer semantic segmentation

Builds [facebook/maskformer-swin-tiny-coco](https://huggingface.co/facebook/maskformer-swin-tiny-coco) for TensorRT with FP32, a batch of one, and one GPU. The semantic task returns COCO class IDs at the original image resolution through the CLI and C/C++ SDK.

The graph implements the Swin-T backbone, the feature pyramid, and the DETR decoder. It combines the predicted masks and class probabilities at stride four. The native runtime resizes the scores before selecting the winning class per pixel.

The engine has a fixed input profile. The default is 800×1344. To use another resolution, set both image dimensions to multiples of 32 up to 1344 at build time. The runtime performs a bilinear resize to the profile. Select the profile that matches the checkpoint processor's aspect-ratio and size-divisor calculation for your input.

The real-checkpoint test compares the CLI and both SDK consumers with the Transformers post-processed mask at the original image size. See [ASSET_LICENSES.md](../../ASSET_LICENSES.md) for the test image and the [original Model Zoo](https://github.com/facebookresearch/MaskFormer/blob/main/MODEL_ZOO.md) for the checkpoint terms.
