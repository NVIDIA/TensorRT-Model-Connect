# I-BERT

This family runs the masked language model head (`IBertForMaskedLM`, `quant_mode=false`) of [I-BERT RoBERTa Base](https://huggingface.co/kssteven/ibert-roberta-base) using a single-sequence TensorRT engine in FP32 (default) or FP16 precision. It serves `masked_text_to_token_scores` (`trtmc::MaskedTextToTokenScores`) with the checkpoint's RoBERTa ByteLevel BPE tokenizer.

## Usage

```bash
python -m tensorrt_model_connect build kssteven/ibert-roberta-base \
  --precision fp32 \
  --output ibert-roberta-base.bundle

trtmc encode ibert-roberta-base.bundle \
  --task masked_text_to_token_scores \
  --text "Paris is the <mask> of France."
```

The runtime accepts either UTF-8 text (framed as `<s> ... </s>` with native ByteLevel BPE tokenization honoring added tokens such as `<mask>` with `lstrip=true`) or caller-supplied token IDs (`--token-ids`). It returns vocabulary logits for every `<mask>` position in input order, or for every position when no `<mask>` is present.

## Scope & Precision

- Supports `IBertForMaskedLM` checkpoints with `quant_mode=false` and `hidden_act="gelu"` (exact `erf` GELU).
- Supports `fp32` (default) and `fp16`. In `fp16`, encoder projection weights are stored in FP16 and cast to FP32 for FP32 GEMM accumulation, while embeddings, residual sums, LayerNorm, scaled dot-product attention, exact GELU, and the LM head stay in FP32.
- Native builds require ICU (`uc` and `i18n`); see `NOTICE` for the ICU license notice.
