# LXMERT pre-cross-modal text features

This family builds the language-only encoder of `unc-nlp/lxmert-base-uncased`
at revision `628572c96242d1496147beec1c13a1bb7869605d` for
`text_to_token_features`, FP32, one sequence, and one GPU.
It includes word, absolute-position, and default token-type embeddings,
embedding LayerNorm, and all nine bidirectional language layers.
The result is a 768-dimensional row per supplied token, before the checkpoint's
visual and cross-modal encoders. ROI inputs, visual relational encoding,
cross-modal attention, pooling, and prediction heads are outside this slice.

Inputs are exact unpadded token IDs and contiguous positions beginning at zero.
Every supplied ID is valid, including zero. Token types are zero. The default
profile covers 1 through 64 tokens and is bounded by learned positions.
No tokenizer assets or region features are required for this feature Task.

The direct test loads the independent Transformers 5.2 `LxmertModel`, invokes
its embeddings and all nine language layers before cross attention, and
compares native token rows at `atol=0.001`, `rtol=0.0001` for lengths
1, 5, 13, 32, and 64, then repeats a short request. It explicitly supplies
zero token types to the reference's documented embedding input.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/lxmert/tests --e2e-model lxmert -q
```

Set `TRTMC_LXMERT_MODEL_DIR` to the pinned checkpoint directory,
`TRTMC_BINARY` to `trtmc`, and `TRTMC_RUNTIME_ROOT` to the native build directory.
