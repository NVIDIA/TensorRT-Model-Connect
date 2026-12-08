# EuroBERT token classification

The EuroBERT family builds
[OpenMed/OpenMed-NER-ChemicalDetect-EuroMed-212M](https://huggingface.co/OpenMed/OpenMed-NER-ChemicalDetect-EuroMed-212M)
as a single-GPU FP32 TensorRT bundle for `text_to_head_scores`.
It accepts a UTF-8 string or token IDs and returns per-token logits in the
checkpoint's label order. Text is tokenized with the checkpoint's BPE and
includes the trailing EOS. Explicit token IDs already represent the complete
sequence. The task returns scores and leaves entity aggregation to the caller.

The FP32 graph uses the stored weights without reduced-precision accumulation.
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
