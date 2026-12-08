# Swin Transformer V2

This family builds `Swinv2ForImageClassification` checkpoints
(`microsoft/swinv2-tiny-patch4-window16-256` in the manifest) for
`image_to_class_scores` as one TensorRT engine at batch 1. It returns the
class logits; `model.py` lists the SwinV2 rules the graph follows
(post-norm residual branches, cosine attention, continuous position bias).
Precision is fp32 only, the checkpoint precision; the checkpoint must ship
`pytorch_model.bin`.

```bash
python -m tensorrt_model_connect build microsoft/swinv2-tiny-patch4-window16-256 \
  --revision f4d3075206f2ad5eda586c30d6b4d0500f312421 -o swinv2.bundle
trtmc classify swinv2.bundle --task image_to_class_scores --image photo.jpg
python -m pytest families/swinv2/tests --e2e-model swinv2 -q
```

## Quantization

FP8 and NVFP4 are not used, and no quantized engine was built or measured on
GPU for this family. The family builds fp32 only, and the FP8 recipes in this
repository run on an fp16 graph, so an fp16 build would come first. SwinV2-tiny
has about 28M parameters (about 110 MB in fp32, about 0.014 ms to read at
about 8 TB/s), so at batch 1 the engine is not bound by weight reads, and its
GEMMs are small (at most 256 tokens per 16 x 16 window). The closest measured
precedent is `timm_swin`: FP8 is 1.02x to 1.07x faster than fp16 for Swin
tiny, small and base (TensorRT 11.4, batch 1), and NVFP4 on top of it was
measured and not shipped: 0.86x to 0.97x of the FP8 speed and 5.2x to 14.3x
the FP8 KL.
