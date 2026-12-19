# MRA Base 512-4

The `mra` family supports [uw-madison/mra-base-512-4](https://huggingface.co/uw-madison/mra-base-512-4)
for `masked_text_to_token_scores`. It builds a strongly typed FP32 TensorRT engine for a
single sequence of up to 512 tokens, including text framing. Its vocabulary comes from the
pinned [FacebookAI/roberta-base](https://huggingface.co/FacebookAI/roberta-base) ByteLevel BPE
tokenizer. The checkpoint ships only the model weights and configuration.

The native task accepts UTF-8 text or pretokenized IDs. It returns vocabulary logits at
all `<mask>` positions, or at every supplied position when there is no mask. Text inputs get
the RoBERTa start and end tokens. Pretokenized inputs are passed as supplied. Runtime padding
is masked and omitted from the result.

The graph selects fine-resolution attention blocks from the coarse block scores and uses
a shared normalization for fine token pairs and coarse value summaries. Its FP32 arithmetic
includes the block reductions, logit selection, exponentials, and layer normalization.

The E2E suite compares native logits with Transformers MRA, whose three CUDA operators are
expressed with PyTorch tensor operations in the CPU test oracle. The reference adapter uses
the additive -10000 padding-mask convention expected by MRA instead of the generic
Transformers minimum-float mask.
The family implements ByteLevel tokenization with ICU Unicode properties.

```bash
python -m pytest families/mra/tests/test_e2e.py --e2e-model mra -q
```
