# Longformer

This family builds `allenai/longformer-base-4096` for `text_to_token_features`
as one TensorRT engine at batch 1. It returns the last hidden state of every
token with the reference's default local-only attention: each token attends to
the tokens within 256 positions (window 512), and no token is global. Precision
is fp32 only, with TF32 disabled. The manifest builds a 1024-token window (the
default is 512); longer inputs are refused.

```bash
python -m tensorrt_model_connect build allenai/longformer-base-4096 \
  --revision 301e6a42cb0d9976a6d6a26a079fef81c18aa895 --max-sequence-length 1024 \
  -o longformer.bundle
trtmc encode longformer.bundle --task text_to_token_features \
  --text "Longformer preserves local context across a long document."
python -m pytest families/longformer/tests --e2e-model longformer -q
```

## Quantization

FP8 and NVFP4 are not used, and no quantized engine was built or measured on
GPU for this family. The family builds fp32 only, and the FP8 recipes in this
repository run on an fp16 graph, so an fp16 build would come first. The 72
layer projections (q, k, v, attention output and two feed-forward projections
in 12 layers) hold about 85M parameters, about 340 MB in fp32, which read in
about 0.04 ms at about 8 TB/s; at batch 1 and 1024 tokens the engine is not
bound by weight reads. The closest measured precedent is `roberta` (the same
base-size layers): FP8 for roberta-base was 1.03x to 1.06x faster than fp16 at
batch 1, seq 512 (TensorRT 11.4), and NVFP4 was not tried there because the
GEMMs at 512 rows are compute bound.
