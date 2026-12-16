# RoFormer (`PeptideCLM-23M-all`)

This family builds and runs bidirectional `RoFormerForMaskedLM` checkpoints such as
[`aaronfeller/PeptideCLM-23M-all`](https://huggingface.co/aaronfeller/PeptideCLM-23M-all) on the
`masked_text_to_token_scores` task (`fp32`, `fp16`, and `bf16`) using a single-GPU TensorRT engine
and a native C++ SMILES Pair Encoding (`SMILES_SPE_Tokenizer`) runtime.

## Checkpoint and Tokenizer Files

`aaronfeller/PeptideCLM-23M-all` publishes `config.json` and `pytorch_model.bin` on Hugging Face
and keeps its SMILES Pair Encoding files (`tokenizer/new_vocab.txt` and `tokenizer/new_splits.txt`)
in [`AaronFeller/PeptideCLM`](https://github.com/AaronFeller/PeptideCLM). `pytorch_model.bin` must
be a single-disk uncompressed (`ZIP_STORED`) PyTorch ZIP archive starting at byte 0 with a
contiguous central directory, valid entry CRCs, little-endian FP32/FP16/BF16 storages, and a
standard `_rebuild_tensor_v2` state-dictionary header without custom hooks or view metadata. Install
`families/roformer/requirements.txt` (`pip install -r families/roformer/requirements.txt` for
reference tokenization) and place `new_vocab.txt` and `new_splits.txt` in `<model_dir>/tokenizer/`
(or directly in `<model_dir>/`; `<model_dir>/tokenizer/` takes precedence, so remove any partial
files from `tokenizer/` before using the flat `<model_dir>/` layout):

```bash
trtmc build /path/to/PeptideCLM-23M-all \
  -o peptideclm.bundle \
  --family roformer \
  --task masked_text_to_token_scores \
  --precision fp32 \
  --max-sequence-length 128
```

## CLI and SDK Execution

Pass a UTF-8 SMILES string containing `[MASK]` (framed natively as `[CLS] ... [SEP]`) or
pre-tokenized token IDs:

```bash
trtmc encode peptideclm.bundle \
  --task masked_text_to_token_scores \
  --text 'CC(=O)[MASK][C@@H](C)C(=O)O'
```

The runtime returns FP32 vocabulary logits `[num_selected, vocab_size]` at all `[MASK]` positions
in input order, or at all non-padding positions when the input contains no `[MASK]`. Third-party
attributions are in `families/roformer/NOTICE`.
