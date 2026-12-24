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
