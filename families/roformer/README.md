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

## FP8 quantization

`--quantization fp8` (with the default `--precision fp32`) quantizes the original
checkpoint while the engine is built; no FP8 weights are stored. No FP8
checkpoint of PeptideCLM exists, so the recipe follows the public FP8 recipes of
small text encoders: every encoder linear W8A8.

| Part | Precision |
|---|---|
| query, key, value, attention output dense, intermediate dense and output dense of all 6 layers | FP8 e4m3: per-tensor weight scale (`amax / 448`), static per-tensor input scale, fp32 Dequantize (the GEMM writes fp32) |
| embeddings, layer norms, rotary tables, attention products and softmax, GELU, masked-LM head | fp32 |

The input scales are `max(abs(input)) / 448` over 576 SMILES strings of the
authors' held-out file (`calibrate_fp8_scales.py`, 512 with 15% `[MASK]` tokens
and 64 without, padded to 128 tokens like the engine), stored in
`fp8_activation_scales.json`. No scale is above 20 times the median of its kind.
Attention is built from explicit matmuls here, so the attention output dense
quantizes too.

TensorRT 11.5, batch 1, engine time against the fp32 default (128 / 512 / 768
tokens):

| GPU | fp32 | FP8 | speed |
|---|---|---|---|
| B200 | 1.08 / 1.91 / 2.71 ms | 0.53 / 0.78 / 1.17 ms | 2.05x / 2.45x / 2.31x |
| B300 | 1.02 / 1.87 / 2.67 ms | 0.49 / 0.81 / 1.26 ms | 2.07x / 2.30x / 2.12x |

The plan is 48 MiB instead of 169 MiB; 42 of its 101 layers are FP8 GEMMs. On
400 other SMILES strings of the same file (4,219 masked tokens, 128-token
engine) the FP8 top token matches PyTorch fp32 at 97.9% of the masks (mean KL
0.0040) and the masked-token accuracy is 69.5% (PyTorch 69.2%), with no
non-finite logit on B200 and B300. The FP8 E2E cases bound the largest logit
error at 1.5 and the cosine at 0.9995 (measured 1.04 and 0.99974); activation
scales scaled by 0.3 give 2.0 to 3.7 and 0.9968 to 0.9993 and fail, scaled by
0.1 they also change the top token.

Running the projections as fp16 GEMMs instead would give about the same time
(0.54 / 0.82 ms at 128 / 512 tokens), but the fp16 and bf16 builds keep fp32
activations on purpose so that projection sums above the fp16 range cannot
overflow (`tests/test_precision_gpu.py`); FP8 keeps that property because its
GEMMs write fp32. NVFP4 was not tried: at batch 1 the 128 to 768 row GEMMs are
compute bound, not bound by weight reads.
