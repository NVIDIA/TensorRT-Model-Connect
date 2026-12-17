# Donut IRS Tax Docs Classifier

This family runs [hsarfraz/donut-irs-tax-docs-classifier](https://huggingface.co/hsarfraz/donut-irs-tax-docs-classifier) through the `image_to_class_scores` Task and the `trtmc classify` CLI. It returns 22 FP32 logits in checkpoint label order. The one-image TensorRT engine uses the pinned checkpoint's 2560 × 1920 input and native FP32 weights.

The runtime resizes decoded RGB images to the fixed input dimensions with Lanczos, following the model card, and applies the checkpoint's normalization. Shifted windows, patch merging and the document classification head are owned by the family.

The premerge cases compare every native logit against the Transformers Donut-Swin encoder, average pooler and the checkpoint author's linear classification head. The displayed inputs are blank IRS forms. See [ASSET_LICENSES.md](../../ASSET_LICENSES.md) for their provenance.
