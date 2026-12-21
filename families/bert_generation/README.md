# BertGeneration encoder

This family builds `ybelkada/random-tiny-BertGenerationModel` at revision
`00adf5448bbb3d7e8d849284d49363a220541039` for `text_to_token_features`.
The strongly typed FP32 graph preserves absolute positions, bidirectional
attention, exact GELU, and both post-residual layer normalizations.

This checkpoint contains random encoder weights and no tokenizer assets.
The native path therefore accepts explicit token IDs. Every supplied ID is
valid, including the padding ID; callers provide an unpadded sequence. Results
retain token IDs and sequence indices without inventing source-text offsets.
Raw text is rejected with an explicit tokenizer error.

The default dynamic profile covers 1–64 tokens. `max_sequence_length` can
select a different upper bound within the learned position capacity. Builds
use one sequence on one GPU, without quantization or a KV cache. The weights-only
PyTorch archive requires this family's optional `requirements.txt` dependency.

After setting `TRTMC_BINARY`, `TRTMC_RUNTIME_ROOT`, and
`TRTMC_BERT_GENERATION_MODEL_DIR`, run:

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/bert_generation/tests --e2e-model bert_generation -q
```

The oracle compares every feature against the upstream Transformers encoder
at multiple sequence lengths, and checks token mapping and invalid requests.

## Quantization

FP8 and NVFP4 are not used, and no quantized engine was built or measured on
GPU for this family. The checkpoint is a random test model: 6 layers of width
36, about 0.1M parameters (a 0.5 MB file), with no trained weights to keep
accurate and no GEMM large enough to gain from 8-bit or 4-bit math. The only
larger public BertGeneration encoder,
`google/bert_for_seq_generation_L-24_bbc_encoder` (24 layers, width 1024),
declares the `BertForSeqGenerationEncoderModel` architecture, which this
family refuses. If it is added, the `bert` family FP8 results for BERT-large
(1.04x to 1.06x over fp16 at 512 tokens) are the closest precedent, and this
family would need an fp16 build first.
