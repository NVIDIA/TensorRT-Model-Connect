# PLBART Model Family

Self-contained TensorRT-Model-Connect family for `PLBartForConditionalGeneration`
checkpoints (for example `uclanlp/plbart-base`) on the
`conditional_text_generation` Task.

## Architecture

- Post-norm encoder-decoder Transformer with learned positional embeddings
  (offset 2), scaled word embeddings (`sqrt(d_model)` when `scale_embedding` is
  enabled), embedding LayerNorm, exact erf-based GELU feed-forward layers, and
  `final_logits_bias`.
- Strongly typed FP32 TensorRT encoder (`encoder.plan`) and decoder
  (`engine.plan`) engines with TF32 disabled for exact parity against the
  PyTorch FP32 reference.
- Native C++ SentencePiece BPE tokenizer with `precompiled_charsmap`
  normalization, Fairseq offset alignment, PLBART special/language tokens, and
  `clean_up_tokenization` decoding.

## Validation

```bash
PYTHONPATH=core/builder:apps/benchmark:. python3 -m tools.model_ci validate
PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest families/plbart/tests -m "not gpu and not trt" -q
TRTMC_BINARY=<build>/trtmc TRTMC_RUNTIME_ROOT=<build> TRTMC_NATIVE_BUILD_DIR=<build> \
  PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest \
  families/plbart/tests/test_e2e.py --e2e-model plbart -q
```
