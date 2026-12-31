# MRA Base 512-4

The `mra` family supports [uw-madison/mra-base-512-4](https://huggingface.co/uw-madison/mra-base-512-4)
for `masked_text_to_token_scores`. It builds a strongly typed TensorRT engine for a
single sequence of up to 512 tokens, including text framing. The engine is fp16 by default;
`--precision fp32` builds the FP32 engine (see Precision). Its vocabulary comes from the
pinned [FacebookAI/roberta-base](https://huggingface.co/FacebookAI/roberta-base) ByteLevel BPE
tokenizer. The checkpoint ships only the model weights and configuration.

The native task accepts UTF-8 text or pretokenized IDs. It returns vocabulary logits at
all `<mask>` positions, or at every supplied position when there is no mask. Text inputs get
the RoBERTa start and end tokens. Pretokenized inputs are passed as supplied. Runtime padding
is masked and omitted from the result.

The graph selects fine-resolution attention blocks from the coarse block scores and uses
a shared normalization for fine token pairs and coarse value summaries. In both precisions
the block reductions, logit selection, exponentials, normalization, layer norms and the
residual stream are FP32.

The E2E suite compares native logits with Transformers MRA, whose three CUDA operators are
expressed with PyTorch tensor operations in the CPU test oracle. The reference adapter uses
the additive -10000 padding-mask convention expected by MRA instead of the generic
Transformers minimum-float mask.
The family implements ByteLevel tokenization with ICU Unicode properties.

```bash
python -m pytest families/mra/tests/test_e2e.py --e2e-model mra -q
```

## Precision

In fp16 the projections, the fine-block attention products (query-key scores and
weights-value), GELU and the tied vocabulary projection are fp16 GEMMs; their results are
cast back to FP32 before the block selection, the shared normalization, the residual adds
and the layer norms. The logits leave the engine as FP32, so the runtime and the bundle
format are the same for both precisions.

TensorRT 11.5.0.63, engine GPU time per call (median, 512-token profile):

| GPU | FP32 | fp16 | speed |
|---|---|---|---|
| B200 | 4.61 ms | 1.32 ms | 3.5x |
| B300 | 4.23 ms | 1.31 ms | 3.2x |

The plan shrinks from 624 to 314 MiB. Against FP32 Transformers on WikiText-103 test text
with 15% of the tokens masked (200 passages of 10 to 128 tokens with 2447 masks, 40 of 300
to 510 tokens with 2157 masks), the fp16 engine ranks the same top token at 99.4% to 99.6%
of the short-passage masks and 99.3% to 99.5% of the long-passage masks (two builds per GPU);
the mean KL is at most 6e-5 and 5e-4, and the masked-token accuracy is 58.2% to 58.3% and
57.0% to 57.1% (FP32: 58.2% and 57.1%). No
output was non-finite. The coarse block selection keeps the 64 best of up to 256 block
pairs per head, so fp16 rounding can swap a block whose score is tied with the cutoff. A
swap moves logits by up to about 3 on long passages and on the full window of one repeated
word, where many coarse scores are equal. The fp16 E2E cases therefore bound the logit
error at 0.5 (measured at most 0.11) with the same top tokens as the reference, and the
full-window logit error at 6 (measured 3.1).
