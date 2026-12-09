# FlauBERT

This family runs the masked language model head of [FlauBERT Base Uncased](https://huggingface.co/flaubert/flaubert_base_uncased) using a single-sequence FP32 TensorRT engine. It serves `masked_text_to_token_scores` with the checkpoint vocabulary.

Tokenize a UTF-8 French prompt containing `<special1>` with the checkpoint's tokenizer from Transformers and the family's `sacremoses` dependency. Pass the resulting JSON array to the CLI or pass those IDs as a token span in the C or C++ SDK.

```bash
token_ids=$(python -m families.flaubert.tokenize "$checkpoint_snapshot" prompt.txt)
trtmc encode flaubert.bundle --task masked_text_to_token_scores --token-ids "$token_ids"
```

The engine accepts up to its configured sequence length, at most 512 tokens including tokenizer framing. It returns one vocabulary-logit row per mask in input order. Without masks it returns one row per non-padding token. The native request uses token IDs.
