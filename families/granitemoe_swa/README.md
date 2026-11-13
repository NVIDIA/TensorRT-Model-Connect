# Granite SWA MoE token features

This family builds `ibm-granite/granite-swash-3b-a600m` at revision
`568a94fcfeff42a8cab9ee2ffea89fde12071282` for `text_to_token_features`,
FP32, one sequence, and one GPU. It implements all 28 causal transformer
blocks, grouped-query attention, learned attention sinks, the checkpoint's
full/sliding attention pattern, rotary positions, residual and embedding
scales, top-four routing over 48 SwiGLU experts, the shared SwiGLU MLP,
and final RMS normalization. It returns 1280-dimensional token rows.

Inputs are exact token IDs and contiguous positions beginning at zero.
Every supplied token is valid, including the pad token ID. The default
profile covers 1 through 192 tokens; local attention uses a 128-token window.
Generation, KV reuse, tokenizer input, tensor parallelism, and reduced
precisions are outside this feature Task slice.

The direct test compares native output with the independent Transformers
5.16.1 FP32 `GraniteMoeSWAModel` at `atol=0.001`, `rtol=0.0001` across
lengths 1, 5, 128, 129, and 192, then repeats a short request on the same
bundle. It also checks invalid native token and position inputs.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/granitemoe_swa/tests --e2e-model granitemoe_swa -q
```

Set `TRTMC_GRANITEMOE_SWA_MODEL_DIR` to the pinned checkpoint directory,
`TRTMC_BINARY` to `trtmc`, and `TRTMC_RUNTIME_ROOT` to the native build directory.
