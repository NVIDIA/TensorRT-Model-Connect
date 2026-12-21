# GroupViT text token features

This family implements the complete text embedding branch of
`nvidia/groupvit-gcc-yfcc` at revision
`751f6d9a37c9e9e42ba527cc99d3c21b137bd2a3` as `text_to_token_features` in
FP32 on one GPU. It consumes pretokenized checkpoint IDs, applies all
12 causal text layers with learned positions and QuickGELU, and final LayerNorm.
The result contains one 256-dimensional feature row per supplied token.

Every supplied ID participates in attention; ID 1 is not implicitly masked.
Raw text tokenization is outside this pretokenized Task path.

The default sequence profile is 1–64 tokens, configurable up to the 77
learned positions. The E2E manifest qualifies lengths 1, 5, 13, 32, and 64,
ID 1 and repeated requests against the independent Transformers FP32 text
transformer's final hidden states at `atol=0.001`, `rtol=0.0001`. Pooled
projected embeddings, image grouping, segmentation, and image/text relevance
are outside this text-only Task implementation.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/groupvit/tests --e2e-model groupvit -q
```

Set `TRTMC_GROUPVIT_MODEL_DIR` to the pinned checkpoint directory,
`TRTMC_BINARY` to `trtmc`, and `TRTMC_RUNTIME_ROOT` to the directory containing
the backend and `libtrtmc_model_groupvit.so`. Without a model directory,
the test requires the pinned checkpoint in the local Hugging Face cache.

## Quantization

FP8 and NVFP4 are not used, and no quantized engine was built or measured on
GPU for this family. The family builds fp32 only, and the FP8 recipes in this
repository run on an fp16 graph, so an fp16 build would come first.

- The text branch has 22.1M weights (about 89 MB in fp32): 12.6M in the token
  embedding, which is a gather, and 9.5M in the 12 layers. At batch 1 the
  engine is not bound by weight reads (the layer weights take about 0.005 ms
  to read at about 8 TB/s).
- The GEMMs are small: at most 77 tokens at width 256 (4 heads, MLP width
  1024). The time is spread over many small GEMM, layer norm, QuickGELU and
  attention kernels that FP8 does not shorten, and the extra Quantize kernels
  add time.
- NVFP4: 4-bit layer weights could save at most the weight-read time above,
  and the activations would still need FP4 quantization at run time.
