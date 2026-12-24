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

## Quantization

`--quantization fp8` builds the encoder with FP8 projections (the default stays
`--quantization none`):

```sh
trtmc build --model-dir <checkpoint> --family xlm_roberta_xl --quantization fp8 --output xlm-roberta-xl-fp8.bundle
```

There is no ModelOpt FP8 checkpoint for XLM-RoBERTa-XL, so the build quantizes the original
checkpoint: per-tensor weight scales `amax / 448` at build time, and static per-tensor activation
scales calibrated once with ModelOpt `FP8_DEFAULT_CFG` (max calibration) and stored in
`fp8_activation_scales.json`, one table per model config (`calibrate_fp8_scales.py`, 512 texts:
multilingual sentences and English Wikipedia paragraphs). Each quantized projection is
`activation -> Quantize -> Dequantize (fp16) -> MatMul` with an FP8 weight. The query, key, value
and attention output projections and both MLP projections of all 36 layers are FP8 (216
projections, no outlier); embeddings, layer norms, GELU, attention matmuls and softmax stay fp16.
A model config without a table, or a projection without an entry, fails the build and names the
calibration tool. The plan inspector shows 144 FP8 GEMM layers on B200 and B300, covering all
216 projections (q, k and v of a layer run as one batched GEMM).

TensorRT 11.5, batch 1, capacity 256 tokens:

| GPU | fp16 ms | FP8 ms | Speedup | Plan fp16 / FP8 (MiB) |
|---|---|---|---|---|
| B200 | 2.79 | 2.14 | 1.30x | 6638 / 3939 |
| B300 | 3.71 | 2.04 | 1.82x | 6638 / 3939 |

Quality on 512 held-out texts (other than the calibration texts) against the PyTorch fp32 model,
same on B200 and B300, no non-finite output:

| Check | fp16 | FP8 |
|---|---|---|
| First-token (CLS) cosine, worst text | 0.999995 | 0.99984 |
| First-token largest abs error, mean / worst text | 0.002 / 0.004 | 0.005 / 0.018 |
| Mean-pooled cosine, mean / worst text | 0.999999 / 0.99997 | 0.99984 / 0.9956 |
| Masked-LM top-1 agreement with fp32 (5788 masked tokens) | 99.3% to 99.6% | 91.8% |
| Masked-LM accuracy (fp32: 60.7%) | 60.8% to 61.0% | 61.5% |

The masked-LM accuracy does not drop: the changed predictions are among close candidates. With
the activation scales multiplied by 0.3 or 0.1 the first-token error grows to 0.19 or 0.46 on
average and masked-LM agreement drops to 74% or 17%, so the FP8 E2E case (first-token
`max_abs_error` 0.05) fails on a broken calibration.
