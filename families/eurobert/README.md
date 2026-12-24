# EuroBERT token classification

The EuroBERT family builds
[OpenMed/OpenMed-NER-ChemicalDetect-EuroMed-212M](https://huggingface.co/OpenMed/OpenMed-NER-ChemicalDetect-EuroMed-212M)
as a single-GPU TensorRT bundle (fp16 by default) for `text_to_head_scores`.
It accepts a UTF-8 string or token IDs and returns per-token logits in the
checkpoint's label order. Text is tokenized with the checkpoint's BPE and
includes the trailing EOS. Explicit token IDs already represent the complete
sequence. The task returns scores and leaves entity aggregation to the caller.

The default limit is 512 tokens. Use a smaller or larger build-time sequence
limit up to the checkpoint's context bound. Oversized requests fail instead
of being silently truncated.

The BPE implementation and Unicode category table were adapted from the
project's OpenAI Privacy Filter family. See [UNICODE_LICENSE.txt](UNICODE_LICENSE.txt)
for the table's source data license.

Regenerate the byte-level pre-tokenizer's Unicode table using the Unicode
Character Database 16.0.0 files `UnicodeData.txt` and `PropList.txt`.

```bash
python families/eurobert/tools/generate_unicode_classes.py UnicodeData.txt PropList.txt \
  families/eurobert/runtime/unicode_classes.h
```

## Precision

The default build is fp16; `--precision fp32` builds the previous fp32 engine (TF32 off). In fp16
the token IDs input and the `logits` output keep their types, the RMS norms take their statistics
in float32 and the classifier head runs in float32; the embeddings, attention and MLP run in fp16.
The largest residual value seen on the evaluation texts is about 140, well inside the fp16 range.

TensorRT 11.5, batch 1, engine capacity 512 tokens (median of 9 rounds of 50 runs):

| GPU | Tokens | fp32 ms | fp16 ms | Speedup |
|---|---|---|---|---|
| B200 | 64 | 1.51 | 0.43 | 3.5x |
| B200 | 512 | 4.29 | 0.65 | 6.6x |
| B300 | 64 | 1.35 | 0.41 | 3.3x |
| B300 | 512 | 4.21 | 0.67 | 6.3x |

The plan shrinks from 810 to 406 MiB. Quality on 512 held-out BC5CDR test texts (384 sentences
and 128 paragraphs of 12 sentences, up to 512 tokens, 50424 tokens), fp16 engine against the
PyTorch fp32 model (TF32 off), no non-finite output on either GPU:

| Check | B200 | B300 |
|---|---|---|
| Token label agreement with fp32 | 100% | 99.994% |
| Agreement on tokens fp32 labels as chemical (5238) | 100% | 99.98% |
| Word-level chemical F1 against the gold labels (fp32: 0.835) | 0.835 | 0.835 |
| Logit cosine per text, mean / worst | 0.99999 / 0.996 | 0.99997 / 0.997 |
| Largest logit error per text, mean / worst | 0.016 / 1.29 | 0.035 / 1.16 |

Each build picks its own kernels: over four B200 builds the worst-text cosine ranged from 0.980 to
0.9994 and the token label agreement stayed at or above 99.996%. The fp16 E2E cases check the logits
of three prompts (one at the 512-token limit) with a cosine floor of 0.9999 and an absolute error
bound of 0.1 (the largest error on these prompts is 0.022).


## Quantization

`--quantization fp8` builds the encoder with FP8 projections (the default stays
`--quantization none`):

```bash
trtmc build --model-dir <checkpoint> --family eurobert --quantization fp8 --output euromed-fp8.bundle
```

There is no ModelOpt FP8 checkpoint for this model, so the build quantizes the original
checkpoint: per-tensor weight scales `amax / 448` at build time, and static per-tensor activation
scales calibrated once with ModelOpt `FP8_DEFAULT_CFG` (max calibration) and stored in
`fp8_activation_scales.json`, one table per model config (`calibrate_fp8_scales.py`, 512 BC5CDR
train texts: 384 sentences and 128 paragraphs of 12 sentences, up to 512 tokens). Each quantized
projection is `activation -> Quantize -> Dequantize (fp16) -> MatMul` with an FP8 weight. The
query, key and value projections and the gate, up and down projections of all 12 layers are FP8
(71 of 72; the down projection of layer 3 has an input scale above 20 times the median of its
kind and stays fp16). The attention output projection stays fp16: TensorRT 11.5 cannot build an
FP8 Quantize on the output of the fused attention. Embeddings, RMS norms, SiLU, attention and the
classifier head stay fp16 or float32 as in the fp16 build. A model config without a table, or a
projection without an entry, fails the build and names the calibration tool. The plan inspector
shows 35 FP8 GEMM layers on B200 and B300, covering all 71 projections (q, k and v of a layer run
as one batched GEMM, gate and up as one dual GEMM).

TensorRT 11.5, batch 1, engine capacity 512 tokens (median of 9 rounds of 50 runs, same job):

| GPU | Tokens | fp16 ms | FP8 ms | Speedup |
|---|---|---|---|---|
| B200 | 64 | 0.433 | 0.390 | 1.11x |
| B200 | 512 | 0.646 | 0.600 | 1.08x |
| B300 | 64 | 0.412 | 0.408 | 1.01x |
| B300 | 512 | 0.667 | 0.639 | 1.04x |

The plan shrinks from 406 to 308 MiB (the 98 MiB of fp16 embeddings stay). The model is small
and the runs are short, so the gain is mostly size; repeated runs moved each number by about 5%.
Quality on the 512 held-out BC5CDR test texts against the PyTorch fp32 model, B200 / B300, no
non-finite output:

| Check | fp16 | FP8 |
|---|---|---|
| Token label agreement with fp32 | 99.99% to 100% | 99.87% |
| Agreement on tokens fp32 labels as chemical (5238) | 99.98% to 100% | 99.47% to 99.50% |
| Word-level chemical F1 against the gold labels (fp32: 0.835) | 0.835 | 0.835 to 0.837 |
| Logit cosine per text, mean / worst | 0.99997 / 0.996 | 0.995 / 0.75 |
| Largest logit error per text, mean | 0.016 to 0.035 | 0.53 to 0.55 |

The changed labels are tokens with close logits; the chemical F1 does not drop. With the activation
scales multiplied by 0.3 or 0.1, the mean text cosine drops to 0.970 or 0.730 and the chemical F1 to
0.838 or 0.004; the FP8 E2E cases fail on both. These cases check the logits of the three prompts
with a cosine floor of 0.999 and an absolute error bound of 0.5 (FP8 reaches at most 0.21 on B200
and B300; scales x0.3 reach 0.74 to 1.58).
