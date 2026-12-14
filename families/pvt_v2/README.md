# PVTv2-B0

This family builds the [OpenGVLab PVTv2-B0 checkpoint](https://huggingface.co/OpenGVLab/pvt_v2_b0) for the native `image_to_class_scores` Task. Pass one RGB image per request. The runtime bilinearly resizes it to 224 × 224 and returns 1,000 checkpoint-order logits with their labels and vocabulary identifier.

The single-GPU TensorRT builder supports FP32, FP16, and BF16. Normalization, attention, spatial averaging, and output scores use FP32. Reduced precision applies to the attention and expanding MLP projections within the encoder. The MLP down-projection stays in FP32. See the repository's [asset licenses](../../ASSET_LICENSES.md) for the test photograph.
