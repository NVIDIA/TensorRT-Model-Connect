# FlauBERT

This family runs the masked language model head of [FlauBERT Base Uncased](https://huggingface.co/flaubert/flaubert_base_uncased) using a single-sequence TensorRT engine (fp16 by default). It serves `masked_text_to_token_scores` with the checkpoint vocabulary.

Tokenize a UTF-8 French prompt containing `<special1>` with the checkpoint's tokenizer from Transformers and the family's `sacremoses` dependency. Pass the resulting JSON array to the CLI or pass those IDs as a token span in the C or C++ SDK.

```bash
token_ids=$(python -m families.flaubert.tokenize "$checkpoint_snapshot" prompt.txt)
trtmc encode flaubert.bundle --task masked_text_to_token_scores --token-ids "$token_ids"
```

The engine accepts up to its configured sequence length, at most 512 tokens including tokenizer framing. It returns one vocabulary-logit row per mask in input order. Without masks it returns one row per non-padding token. The native request uses token IDs.

## Precision

The default build is fp16; `--precision fp32` builds the previous fp32 engine (TF32 off). The token
IDs input and the float32 `logits` output keep their types; the layer norms take their statistics in
float32 and the embeddings, attention and feed-forward layers run in fp16. The largest layer output
on the evaluation texts is about 1050, well inside the fp16 range.

TensorRT 11.5, batch 1, 512-token engine (median of 9 rounds of 50 runs):

| GPU | fp32 ms | fp16 ms | Speedup |
|---|---|---|---|
| B200 | 4.36 | 1.01 | 4.3x |
| B300 | 3.89 | 0.98 | 4.0x |

The plan shrinks from 723 to 364 MiB. Quality on 512 held-out French texts (384 sentences from
`papluca/language-identification` and the first 2500 characters of 128 French Wikipedia articles),
15% of the tokens masked (11429 masks), fp16 engine against the PyTorch fp32 model, no non-finite
output on either GPU:

| Check | B200 | B300 |
|---|---|---|
| Masks with the same top token as fp32 | 98.98% | 99.08% |
| Top-1 accuracy against the original token (fp32: 60.17%) | 60.15% | 60.13% |
| fp32 top token within the fp16 top 5 | 100% | 100% |
| Logit cosine per mask, mean / worst | 0.99983 / 0.960 | 0.99983 / 0.960 |

The changed top tokens are masks whose two best fp32 scores are close. The fp16 E2E cases check
three prompts (a single mask, two masks and a five-mask paragraph) for the same top tokens and a
largest logit error of at most 0.75 (the largest error on these prompts is 0.37).

## Quantization

`--quantization fp8` builds the encoder with FP8 projections (the default stays
`--quantization none`):

```bash
trtmc build --model-dir <checkpoint> --family flaubert --quantization fp8 --output flaubert-fp8.bundle
```

There is no ModelOpt FP8 checkpoint for this model, so the build quantizes the original
checkpoint: per-tensor weight scales `amax / 448` at build time, and static per-tensor activation
scales calibrated once with ModelOpt `FP8_DEFAULT_CFG` (max calibration) and stored in
`fp8_activation_scales.json`, one table per model config (`calibrate_fp8_scales.py`, 512 French
calibration texts from the same sources as the evaluation texts, without overlap). Each quantized
projection is `activation -> Quantize -> Dequantize (fp16) -> MatMul` with an FP8 weight. The query,
key, value and output projections and both feed-forward projections of all 12 layers are FP8 (72
projections; no input scale is above 20 times the median of its kind). Embeddings, layer norms,
GELU, attention and the vocabulary head stay as in the fp16 build. A model config without a table,
or a projection without an entry, fails the build and names the calibration tool. The plan
inspector shows 48 FP8 GEMM layers on B200 and B300, covering all 72 projections (q, k and v of a
layer run as one batched GEMM).

TensorRT 11.5, batch 1, 512-token engine (median of 9 rounds of 50 runs, same job):

| GPU | fp16 ms | FP8 ms | Speedup |
|---|---|---|---|
| B200 | 1.008 | 0.978 | 1.03x |
| B300 | 0.982 | 0.893 | 1.10x |

The plan shrinks from 364 to 285 MiB (the tied fp16 vocabulary table stays). Quality on
the 512 held-out French texts (11429 masks) against the PyTorch fp32 model, same on B200 and B300,
no non-finite output:

| Check | fp16 | FP8 |
|---|---|---|
| Masks with the same top token as fp32 | 98.98% to 99.08% | 91.93% |
| Top-1 accuracy against the original token (fp32: 60.17%) | 60.13% to 60.15% | 59.77% |
| fp32 top token within the engine top 5 | 100% | 99.55% |
| Logit cosine per mask, mean | 0.99983 | 0.99433 |

FP8 changes the top token at about 8% of the masks, almost always to another of the fp32 top 5,
and the accuracy against the original tokens drops by 0.4 points. With the activation scales
multiplied by 0.3 or 0.1, the top-token agreement drops to 48% or 2.6%. The FP8 E2E cases check
the three prompts for the same top tokens and a largest logit error of at most 4.0 (FP8 reaches at
most 2.84 on B200 and B300); they fail with the scales multiplied by 0.3 or 0.1.
