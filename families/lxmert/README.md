# LXMERT pre-cross-modal text features

This family builds the language-only encoder of `unc-nlp/lxmert-base-uncased`
at revision `628572c96242d1496147beec1c13a1bb7869605d` for
`text_to_token_features`, fp16 by default (`--precision fp32` for float32),
one sequence, and one GPU.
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

## Precision

The engine builds in fp16 by default; `--precision fp32` builds the float32
engine (TF32 off). In fp16 every weight, the embeddings, projections,
attention and GELU run in fp16, the layer-norm statistics stay float32 and the
features are returned as float32, so the runtime is unchanged. Engine time
(TensorRT 11.5, default 64-token profile, median of back-to-back enqueues):

| GPU | fp32, 16 / 64 tokens | fp16 (default), 16 / 64 tokens |
|---|---|---|
| B200 | 1.02 / 1.05 ms | 0.26 / 0.25 ms |
| B300 | 1.01 / 1.02 ms | 0.26 / 0.25 ms |

The plan is 168 MiB instead of 335 MiB. On 128 held-out WikiText-2 test
paragraphs (96 of 64 tokens and 32 shorter, 7,367 token rows) the fp16
features differ from the float32 Transformers model by at most 0.0046
relative L2 per token row (median 0.0020, lowest cosine 0.99999, largest
element error 0.09); PyTorch in fp16 gives 0.0019. The fp16 E2E case bounds
the largest element error at 1.0 and the relative L2 error of every token
row at 0.1 (measured at most 0.25 and 0.025 on B200 and B300); the
fp32 case keeps `atol=0.001`, `rtol=0.0001`.
