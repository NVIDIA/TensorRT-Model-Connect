# Funnel

Install this family's build dependencies with
`python -m pip install -r families/funnel/requirements.txt`.

Native token features for `funnel-transformer/small` at revision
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
whose pooling geometry differs. The engine builds in fp16 (the default) or fp32.
Requests outside the built capacity, quantization, batching, and KV caches are
rejected.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/funnel/tests --e2e-model funnel -q
```

Set `TRTMC_FUNNEL_MODEL_DIR`, `TRTMC_BINARY`, and `TRTMC_RUNTIME_ROOT` to the
pinned checkpoint, native CLI, and DSO directory. The E2E compares every returned
feature against the independent padded Transformers reference for lengths
1, 5, 13, 32, 64, and 5, and checks token mapping and invalid requests. The fp32
case bounds every value (1e-3); the fp16 case bounds each token row's relative L2
error (0.03) and cosine (0.9995). Unit tests pin class duplication, decoder tail
zeros, and both kinds of relative tables.

## Precision

The default build is fp16: the encoder and decoder layers (projections, attention
score terms, attention-weighted sum, GELU-new, residual stream) run in float16. The
embedding table and its layer norm, the layer-norm statistics, the padding mask, the
softmax and the pooled mask stay float32; the engine still reads int32 IDs and a
float32 mask and writes float32 features. `--precision fp32` builds the float32
engine (TF32 off).

TensorRT 11.5, one sequence, CUDA-graph replay of the engine:

| Build | B200, capacity 64 | B300, capacity 64 | B200, capacity 512 | B300, capacity 512 | Plan (64) |
|---|---|---|---|---|---|
| fp32 | 1.486 ms | 1.444 ms | 3.293 ms | 3.166 ms | 473 MiB |
| fp16 (default) | 0.472 ms (3.15x) | 0.436 ms (3.31x) | 0.799 ms (4.12x) | 0.771 ms (4.11x) | 283 MiB |

On 1372 held-out texts (872 SST-2 validation sentences and 500 WikiText-2 test
paragraphs, capacity 64) the fp16 token features have a cosine of at least 0.99995
to the Transformers fp32 features (relative L2 error per token at most 0.01), a
linear SST-2 probe trained on fp32 features gives the same label on all 872
sentences, and no output is non-finite. The largest hidden value of the reference
on these texts is 14.5.
