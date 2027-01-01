# Nyströmformer

This family builds [uw-madison/nystromformer-512](https://huggingface.co/uw-madison/nystromformer-512)
for the `masked_text_to_token_scores` Task on TensorRT. It builds one sequence on one
device, in fp16 by default (`--precision fp32` builds the FP32 engine).

```sh
trtmc build uw-madison/nystromformer-512 -o nystromformer.bundle
trtmc encode nystromformer.bundle --task masked_text_to_token_scores \
  --text 'The capital of France is [MASK].'
```

Text requests use the checkpoint's ALBERT tokenizer. Pre-tokenized requests
provide the complete sequence. The task returns one vocabulary-logit row per
`[MASK]`, or all positions when there are no masks. The checkpoint's position
table allows 510 sequence positions plus its two reserved table rows.

The checkpoint uses full attention and a depthwise convolution on the values.
The engine runs each input at its actual length so the convolution sees the
same sequence boundary as the Transformers reference.

## Precision

In fp16 the weights, embeddings, residual stream, attention, value convolution
and GEMMs are float16; every layer norm takes its statistics in float32, and the
logits leave the engine as float32, so the runtime and the bundle format are the
same for both precisions. The hidden states stay below 13 on WikiText-2 text (fp16
limit 65504).

TensorRT 11.5.0.63, engine GPU time per call (median), one sequence:

| Sequence | B200 FP32 | B200 fp16 | B300 FP32 | B300 fp16 |
|---|---|---|---|---|
| 64 tokens | 1.77 ms | 0.69 ms | 1.63 ms | 0.65 ms |
| 510 tokens | 4.69 ms | 1.12 ms | 4.61 ms | 1.00 ms |

The plan shrinks from 506 to 210 MiB. Against the FP32 Transformers model on
held-out WikiText-2 test passages with 15% of the tokens masked (1107 masks at
up to 64 tokens, 1185 masks at up to 510 tokens), the fp16 engine ranks the same
top token at 99.7% to 99.9% of the masks, the mean KL is at most 2e-5, the largest
logit difference is 0.09, and the masked-token accuracy stays within 0.2 points of
FP32 (45.0% and 55.5%). No output was non-finite.

## Quantization

`--quantization fp8` (with the fp16 default) builds an FP8 engine; the default stays
`--quantization none`. No FP8 or NVFP4 checkpoint of this model exists, and no scale is
stored in the repository: every scale is computed from the checkpoint while the engine
is built.

- Quantized: the query, key and value projections (one shared input Quantize), the
  intermediate and the output projection of all 12 layers: FP8 e4m3 weights with one
  per-tensor scale (`amax / 448`) and static per-tensor input scales.
- Kept fp16: embeddings, value convolution, attention, the attention output projection
  (no speed gain and more loss when quantized), layer norms and the masked-language-model
  head.
- Input scales: the build first compiles the fp16 engine with one extra output per
  quantized projection input (its largest magnitude) and runs it on the English passages
  of `calibration_text.py`, tokenized with the checkpoint's tokenizer: each passage alone,
  its first 14 tokens, the passages joined to the full 510-token length, and copies of all
  of these with every seventh token masked (100 sequences, 5360 tokens). Each scale is
  the largest magnitude over these runs divided by 448. This doubles the build time
  (B200 41 -> 81 s, B300 55 -> 107 s).

TensorRT 11.5.0.63, engine GPU time per call (median), one sequence:

| Sequence | B200 fp16 | B200 FP8 | B300 fp16 | B300 FP8 |
|---|---|---|---|---|
| 64 tokens | 0.69 ms | 0.68 ms | 0.65 ms | 0.64 ms |
| 510 tokens | 1.15 ms | 1.16 ms | 1.06 ms | 1.05 ms |

The speed is the same as fp16: the GEMMs are about 16% of the fp16 time at 64 tokens;
the depthwise value convolution, norms and other small kernels take the rest. The plan
shrinks from 210 to 137 MiB. Against the FP32 Transformers model on the held-out
WikiText-2 test passages of the Precision section, the FP8 engine ranks the same top
token at 95.7% to 96.5% of the masks, the mean KL is 0.0058 to 0.0066, the largest logit
difference is 1.8, and the masked-token accuracy stays within 0.2 points of FP32
(44.8% to 44.9% and 55.5% to 55.6%). No output was non-finite.

NVFP4 is not offered: with NVFP4 on one projection kind at a time the mean KL was 0.019
to 0.042, 9 to 12 times the FP8 value of the same kind; with the intermediate and output
projections both in NVFP4 every output was NaN; and the engine was slower than FP8
(B200 64 tokens: 0.72 to 0.81 ms).
