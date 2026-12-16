# Funnel

Install this family's build dependencies with
`python -m pip install -r families/funnel/requirements.txt`.

Native FP32 token features for `funnel-transformer/small` at revision
`81e9124473a26bd4ff7244e1c1c544ef8e22ed08`.

The task is `text_to_token_features`. The family owns the complete three-block
encoder and two-layer upsampling decoder, including relative-shift attention,
same-segment attention bias, query-only mean pooling, separate class-token
handling, GELU-new, and the decoder's zero-filled truncated tail.

Supply pretokenized IDs. The runtime pads to the built capacity, masks only its
appended padding, evaluates the full encoder/decoder, and returns the original
token rows in order. Every supplied ID is valid, including ID 0. All segment
IDs are zero. Positions restart for each request. Raw-text tokenization and
paired segment IDs are not supported.

The default padded capacity is 64. Set `max_sequence_length` at build time to
a multiple of four between 8 and 512. Outputs follow the reference evaluated
at that padded capacity; they do not claim equality with an unpadded reference
whose pooling geometry differs. Requests outside the built capacity, FP16,
quantization, batching, and KV caches are rejected.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/funnel/tests --e2e-model funnel -q
```

Set `TRTMC_FUNNEL_MODEL_DIR`, `TRTMC_BINARY`, and `TRTMC_RUNTIME_ROOT` to the
pinned checkpoint, native CLI, and DSO directory. The E2E compares every returned
feature against the independent padded Transformers reference for lengths
1, 5, 13, 32, 64, and 5, and checks token mapping and invalid requests. Unit tests
pin class duplication, decoder tail zeros, and both kinds of relative tables.
