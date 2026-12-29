# Megatron-BERT

This family builds a single-device TensorRT encoder for
[UFNLP/gatortron-base](https://huggingface.co/UFNLP/gatortron-base), in fp16 by
default (`--precision fp32` builds the FP32 engine). It uses the
checkpoint's WordPiece tokenizer, bidirectional attention, pre-LayerNorm blocks
and final normalization. It exposes `TextToTokenFeatures` through the SDK,
returning the last hidden state of each input token, and the legacy `encoding`
interface returns the unnormalized CLS row.

Text requests add CLS and SEP and truncate from the right to the engine window.
A request that supplies token IDs uses the IDs as given. The model accepts one
sequence of up to 512 tokens for GatorTron-Base. Padding rows are excluded from
the result. The builder uses the original, locally cached PyTorch checkpoint
and vocabulary without changing either file.

Run the pinned premerge cases with
`pytest families/megatron_bert/tests/test_e2e.py --e2e-testcase gatortron-base`
(FP32) and `--e2e-testcase gatortron-base-fp16` in the native runtime
environment. They check every token and feature row against the FP32
Transformers AutoModel: the FP32 case with a minimum per-token cosine of 0.99999
and a maximum relative L2 of 0.001, the fp16 case with 0.9999 and 0.02
(measured 0.99999 and 0.003 to 0.004). The native WordPiece implementation uses Unicode data
distributed under [runtime/UNICODE-LICENSE.txt](runtime/UNICODE-LICENSE.txt).

## Precision

In fp16 the weights, embeddings, residual stream, attention and GEMMs are float16;
every layer norm takes its statistics in float32 and the final layer norm writes the
float32 features. The engine still reads the float32 padding mask (the lowest float
marks padding and becomes -inf in fp16) and writes float32 features, so the runtime
and the bundle format are the same for both precisions. `--precision fp32` builds the
previous engine (TF32 off). Both use builder optimization level 1: level 3 makes the
fp16 engine 6% faster on B200 but 10% slower on B300 at 512 tokens.

TensorRT 11.5.0.63, engine GPU time per call (median of 7 interleaved rounds of 300
calls, two builds each), one sequence:

| Engine window | B200 FP32 | B200 fp16 | B300 FP32 | B300 fp16 |
|---|---|---|---|---|
| 512 tokens (default) | 11.24 ms | 1.32 ms (8.5x) | 9.49 ms | 1.17 ms (8.1x) |
| 128 tokens | 5.03 ms | 0.96 ms (5.2x) | 4.85 ms | 0.85 ms (5.7x) |

The plan shrinks from 1352 to 679 MiB. The residual stream peaks at about 3.5e3 on
WikiText-2 text (fp16 limit 65504) and no output was non-finite.

Quality against the FP32 Transformers model on held-out WikiText-2 test text
(B200 / B300):

| Check | FP32 engine | fp16 engine |
|---|---|---|
| Masked-token accuracy, checkpoint MLM head on the engine features (128 passages, 15% masked, 7180 masks; Transformers 61.89%) | 61.89% / 61.89% | 61.89% / 61.88% |
| Same top token as Transformers | 100% / 100% | 99.9% / 99.8% |
| Mean KL at the masks | < 1e-10 | 2e-6 / 1e-5 |
| Mean per-token feature cosine (97 passages, 37319 tokens) | 1.000000 | 0.999997 / 0.999983 |

A few frequent function-word tokens ("the", ",") are sensitive: 13 of 37319 tokens
stay under a cosine of 0.999 in fp16 (lowest 0.98).

## FP8 quantization

`--precision fp16 --quantization fp8` quantizes the original checkpoint at build
time. No FP8 or NVFP4 GatorTron checkpoint and no official quantization config
exist, so the recipe is the one of the BERT family and the public FP8 recipes of
small text encoders: query, key, value, `intermediate.dense` and `output.dense` of
all 24 layers get per-tensor FP8 weights (amax / 448) and static activation scales
from `fp8_activation_scales.json` (ModelOpt `FP8_DEFAULT_CFG`, max calibration over
544 WikiText-2 training passages, see `calibrate_fp8_scales.py`). Query, key and
value share one Quantize. The attention output projection, embeddings, layer norms,
attention, GELU and the final layer norm stay fp16 (layer-norm statistics in
float32). FP8 builds use builder optimization level 3. The default stays
`--quantization none`.

TensorRT 11.5.0.63, engine GPU time per call (same method as above), one sequence:

| Engine window | GPU | fp16 default (level 1) | fp16 at level 3 | FP8 | FP8 vs default |
|---|---|---|---|---|---|
| 512 tokens (default) | B200 | 1.32 ms | 1.25 ms | 1.09 ms | 1.22x |
| 512 tokens (default) | B300 | 1.17 ms | 1.29 ms | 0.96 ms | 1.22x |
| 128 tokens | B200 | 0.96 ms | 0.71 ms | 0.64 ms | 1.50x |
| 128 tokens | B300 | 0.85 ms | 0.86 ms | 0.65 ms | 1.31x |

FP8 is 1.12x to 1.34x faster than fp16 built at the same level 3. The plan shrinks
from 679 to 417 MiB (-39%).

Quality against the FP32 Transformers model on the same held-out data as above
(B200 / B300):

| Check | fp16 | FP8 |
|---|---|---|
| Masked-token accuracy (Transformers 61.89%) | 61.89% / 61.88% | 61.69% / 62.14% |
| Same top token as Transformers | 99.9% / 99.8% | 95.8% / 95.6% |
| Mean KL at the masks | 2e-6 / 1e-5 | 0.0072 / 0.0074 |
| Mean per-token feature cosine | 0.999997 / 0.999983 | 0.9959 / 0.9959 |

No output was non-finite. The feature cosine is lowest for frequent function-word
tokens ("the", ",", "of"), the tokens that also move most in fp16; leaving any one
projection kind (query/key/value, `intermediate.dense`, `output.dense`) or the first
and last two layers in fp16 does not remove it. The attention output projection
builds as FP8 on TensorRT 11.5 but gains at most 3% (none at 128 tokens) with a
higher KL (0.0082), so it stays fp16.

The FP8 premerge case (`gatortron-base-fp8`) allows a minimum per-token cosine of
0.98 and a maximum relative L2 of 0.25 (measured 0.996 and 0.09). With every
activation scale multiplied by 0.1 or 0.3 the case fails.

NVFP4 was not tried: at one sequence of at most 512 rows the GEMMs are compute
bound and the FP8 projection weights (264 MiB) take about 0.035 ms to read, 3% to 5%
of a call, so 4-bit weights could not pay for the extra dynamic quantize of each
projection.
