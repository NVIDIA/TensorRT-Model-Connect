# Granite 4.0 Hybrid

This family runs `text_continuation` for [Granite 4.0 H 350M](https://huggingface.co/ibm-granite/granite-4.0-h-350m)
with TensorRT in BF16 or FP32 on one GPU. It supports the checkpoint's dense shared MLP, Mamba-2 layers with one state
group, and grouped-query attention without positional embeddings. It accepts a text prefix or a prefix of token IDs.

The bundle owns a single-token TensorRT engine for prefill and decode. The runtime appends attention keys and values
and advances convolution and SSM state after each token. The combined prompt and generation budget must fit the
bundle's configured sequence length. The default build capacity is 4,096 tokens.

The family's E2E cases exercise text tokenization and greedy generation against the pinned Transformers reference.

## Quantization

`--quantization fp8` (with `--precision bf16`) quantizes the checkpoint while the engine is built (no FP8
checkpoint of Granite 4.0 H 350M is published; FP8 weights are never stored). The recipe follows the published
FP8 recipes of hybrid Mamba2 models (Nemotron-H, Granite 4.0 H): the Mamba `in_proj` and `out_proj` and the shared
MLP `input_linear` and `output_linear` of every layer become FP8 GEMMs (W8A8, per-tensor weight scale
`amax / 448`, static per-tensor activation scales). The attention projections, the causal convolution, the state
recurrence, the norms and the tied embedding and head stay unquantized, and so do the shared MLP `output_linear`
of layers 9, 13 and 31, whose inputs are more than 10 times the median of their kind. The activation scales in
`fp8_activation_scales.json` come from ModelOpt `FP8_DEFAULT_CFG` max calibration (`calibrate_scales.py`, 512
windows of at most 512 tokens of Nemotron post-training text); another checkpoint is refused. The default stays
`--quantization none`.

TensorRT 11.5, default 4,096-token capacity, engine time per token step (prefill and decode both run one token
per step); quality on 64 held-out 256-token text windows (16,384 positions), teacher-forced, against
Transformers FP32:

| Build | GPU | ms per token | Plan MiB | KL | Top-1 | Perplexity |
|---|---|---|---|---|---|---|
| BF16 | B200 | 1.82 | 1233 | 3.9e-4 | 99.3% | 8.327 |
| FP8 | B200 | 1.63 | 716 | 0.0185 | 94.3% | 8.525 |
| BF16 | B300 | 1.73 | 1233 | 3.9e-4 | 99.3% | 8.327 |
| FP8 | B300 | 1.55 | 716 | 0.0199 | 94.6% | 8.548 |

Transformers FP32 perplexity on the same tokens is 8.322. FP8 is 1.12x faster on both GPUs with a 42% smaller
plan; no logit was non-finite. Other recipes were measured on B200 and are not offered: adding the attention
projections (KL 0.028, 1.13x), the first and last two layers unquantized (KL 0.016, 1.08x) and only the
projections after a norm (KL 0.013, 1.02x). The FP8 E2E case checks the expected answer and the teacher-forced
KL and top-1 agreement of the bundle's engine on an English passage.
