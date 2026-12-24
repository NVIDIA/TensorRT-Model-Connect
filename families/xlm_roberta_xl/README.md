# XLM-RoBERTa-XL

The `xlm_roberta_xl` family builds [facebook/xlm-roberta-xl](https://huggingface.co/facebook/xlm-roberta-xl)
(`model_type=xlm-roberta-xl`, 36 pre-normalized encoder layers, hidden size 2560) for the
`encoding` Task. The bundle holds one TensorRT plan for the encoder and the checkpoint's Unigram
tokenizer; the native runtime tokenizes the text, runs the encoder and returns the final hidden
states.

```sh
trtmc build --model-dir <checkpoint> --family xlm_roberta_xl --output xlm-roberta-xl.bundle
```

`--max-sequence-length` sets the token capacity of the engine (default 256).

## Precision

The default build is fp16; `--precision fp32` builds the previous fp32 engine (TF32 off). In fp16
the engine inputs and the `hidden_states` output stay float32, the layer norms take their
statistics in float32 and the padding mask is built in float32; the embeddings, attention and MLP
run in fp16. The largest residual value seen on the calibration texts is about 6e3, well inside
the fp16 range.

TensorRT 11.5, batch 1, capacity 256 tokens (median of 9 rounds of 20 runs):

| GPU | fp32 ms | fp16 ms | Speedup | Plan fp32 / fp16 (MiB) |
|---|---|---|---|---|
| B200 | 35.1 | 2.79 | 12.6x | 13262 / 6638 |
| B300 | 31.7 | 3.71 | 8.6x | 13262 / 6638 |

Quality on 512 texts (multilingual sentences and English Wikipedia paragraphs, up to 256 tokens),
fp16 engine against the PyTorch fp32 model (TF32 off), no non-finite output on either GPU:

| Check | B200 | B300 |
|---|---|---|
| First-token (CLS) cosine, worst text | 0.999995 | 0.999996 |
| First-token largest abs error, worst text | not measured | 0.004 |
| Mean-pooled cosine, worst text | 0.99995 | 0.99997 |
| Masked-LM top-1 agreement with fp32 (5788 masked tokens) | 99.6% | 99.3% |
| Masked-LM accuracy (fp32: 60.7%) | 60.8% | 61.0% |

The mean per-token cosine is 0.99998; the lowest values are on a few punctuation tokens (worst
0.72 on B200 and 0.38 on B300). The fp16 E2E case checks the first-token encoding with
`max_abs_error` 0.02.
