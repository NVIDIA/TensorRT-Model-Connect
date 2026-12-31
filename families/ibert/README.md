# I-BERT

This family runs the masked language model head (`IBertForMaskedLM`, `quant_mode=false`) of [I-BERT RoBERTa Base](https://huggingface.co/kssteven/ibert-roberta-base) using a single-sequence TensorRT engine in FP16 (default) or FP32 precision. It serves `masked_text_to_token_scores` (`trtmc::MaskedTextToTokenScores`) with the checkpoint's RoBERTa ByteLevel BPE tokenizer.

## Usage

```bash
python -m tensorrt_model_connect build kssteven/ibert-roberta-base \
  --output ibert-roberta-base.bundle

trtmc encode ibert-roberta-base.bundle \
  --task masked_text_to_token_scores \
  --text "Paris is the <mask> of France."
```

The runtime accepts either UTF-8 text (framed as `<s> ... </s>` with native ByteLevel BPE tokenization honoring added tokens such as `<mask>` with `lstrip=true`) or caller-supplied token IDs (`--token-ids`). It returns vocabulary logits for every `<mask>` position in input order, or for every position when no `<mask>` is present.

## Scope & Precision

- Supports `IBertForMaskedLM` checkpoints with `quant_mode=false` and `hidden_act="gelu"` (exact `erf` GELU).
- Supports `fp16` (default) and `fp32`. In `fp16`, the weights, embeddings, residual stream, projections, attention, exact GELU and the LM head run in float16; every LayerNorm takes its statistics in float32 and the decoder bias is added in float32, so the logits leave the engine as float32. `fp32` builds the FP32 engine with TF32 off. A checkpoint with a weight above the float16 range is refused in `fp16`; build it with `--precision fp32`.
- Native builds require ICU (`uc` and `i18n`); see `NOTICE` for the ICU license notice.

### FP16 default

TensorRT 11.5.0.63, batch 1, engine GPU time per call (median), the default 512-token engine and a 64-token engine (`--max-sequence-length 64`):

| Engine | B200 FP32 | B200 FP16 | B300 FP32 | B300 FP16 |
|---|---|---|---|---|
| 512 tokens (default) | 4.06 ms | 0.98 ms | 3.73 ms | 0.97 ms |
| 64 tokens | 1.53 ms | 0.37 ms | 1.46 ms | 0.39 ms |

The plan shrinks from 624 to 315 MiB. On held-out WikiText-2 test passages with 15% of the tokens masked (2077 masks in 40 passages at 512 tokens, 1012 masks in 200 passages at 64 tokens), the FP16 engine ranks the FP32 Transformers top token first at 99.4% to 99.7% of the masks, the mean KL divergence is at most 6e-5, the largest logit difference is 0.43, and the masked-token accuracy stays at 64.1% (512 tokens) and 43.1% to 43.2% (64 tokens), the FP32 values. The hidden states of the FP32 model stay below 28 in magnitude on this text, far under the float16 limit. No output was non-finite.
