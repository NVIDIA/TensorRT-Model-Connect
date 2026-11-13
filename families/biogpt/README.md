# BioGPT

This family builds `microsoft/biogpt` revision
`eb0d815e95434dc9e3b78f464e52b899bee7d923` for native `ITextGeneration`.
The selected profile uses FP32, batch size one, tensor parallel size one,
a 128-position cache, and raw greedy generation.

The decoder preserves scaled token embeddings, learned positions with the
published two-position offset, pre-normalized attention and feed-forward
branches, ERF GELU, final normalization, and the tied output projection.
Upstream BioGPT uses LayerNorm's default epsilon `1e-5` even though its
published configuration contains `layer_norm_eps=1e-12`; this family follows
the reference implementation. All GPU math runs through TensorRT.

The native tokenizer implements the checkpoint's English Moses preprocessing,
Unicode word BPE, special tokens, and Moses detokenization. The builder stores
the upstream Sacremoses character tables, expressions, and abbreviation lists
as bundle data. The runtime requires ICU and has no Python dependency.

Install `requirements.txt` and `tests/requirements.txt`. Build
`trtmc_model_biogpt`, `biogpt_e2e`, and `biogpt_tokenizer`, and set
`TRTMC_RUNTIME_ROOT` to the build directory. Set `TRTMC_BIOGPT_MODEL_DIR` to the
pinned local checkpoint.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python3 -m tools.model_ci validate
PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest \
  families/biogpt/tests --e2e-model biogpt -q
```

The selected test compares all logits and cache tensors with unmodified
Transformers 5.3.0 at FP32 absolute and relative tolerance `5e-5`. It requires
exact token IDs and decoded text for the real checkpoint, including repeated
requests and recovery after cache overflow. Focused native tokenizer cases
cover biomedical punctuation, abbreviations, numbers, Unicode, contractions,
special tokens, and empty inputs.
