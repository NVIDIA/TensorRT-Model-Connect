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
whose pooling geometry differs. The engine builds in fp16 (the default) or fp32,
optionally with FP8 projections (see below). Requests outside the built capacity,
other quantization formats, batching, and KV caches are rejected.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/funnel/tests --e2e-model funnel -q
```

Set `TRTMC_FUNNEL_MODEL_DIR`, `TRTMC_BINARY`, and `TRTMC_RUNTIME_ROOT` to the
pinned checkpoint, native CLI, and DSO directory. The E2E compares every returned
feature against the independent padded Transformers reference for lengths
1, 5, 13, 32, 64, and 5, and checks token mapping and invalid requests. The fp32
case bounds every value (1e-3); the fp16 case bounds each token row's relative L2
error (0.03) and cosine (0.9995), and the FP8 case the same two values at 0.2 and
0.98 for three tokenized English sentences. Unit tests pin class duplication, decoder tail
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

## FP8 quantization

`--quantization fp8` (with the default fp16 precision) quantizes the original
checkpoint at build time. `q_head`, `k_head`, `v_head`, `post_proj`, `ffn.linear_1`
and `ffn.linear_2` of the 12 encoder and 2 decoder layers (84 projections) get
per-tensor FP8 weights (amax / 448) and static activation scales from
`fp8_activation_scales.json`. The scales were calibrated once with
`calibrate_fp8_scales.py` (largest input of each projection over 256 SST-2 training
sentences and 256 WikiText-2 validation paragraphs at capacity 64, divided by 448);
FP8 weights are never stored. Dequantize and the GEMMs run in fp16; the embedding
table, the relative-position projection, layer norms, attention score and
weighted-sum matmuls, softmax, pooling and upsampling are not quantized. FP8 with
`--precision fp32` raises, and so does a checkpoint without calibrated scales.

TensorRT 11.5, one sequence, CUDA-graph replay of the engine:

| Build | B200, capacity 64 | B300, capacity 64 | B200, capacity 512 | B300, capacity 512 | Plan (64) |
|---|---|---|---|---|---|
| fp16 (default) | 0.472 ms | 0.436 ms | 0.799 ms | 0.771 ms | 283 MiB |
| fp16 + FP8 | 0.421 ms (1.12x) | 0.398 ms (1.10x) | 0.753 ms (1.06x) | 0.718 ms (1.07x) | 190 MiB |

On the 1372 held-out texts (capacity 64) the FP8 token features have a mean
cosine of 0.997 to the Transformers fp32 features (lowest 0.960) and a mean
relative L2 error per token of 0.078 (at most 0.28); the SST-2 probe gives the same
label on 849 to 851 of 872 sentences (accuracy 69.2% to 69.4% against 69.3%), and
no output is non-finite. The error is spread over all layers: leaving the attention
output, `ffn.linear_2` or both FFN projections in fp16 lowers the mean error only to
0.057 to 0.073 and removes most of the speed gain. Inputs far from text lose more:
on 300 sequences of random token IDs the mean relative L2 error per sequence is
0.11 (median, at most 0.24), and on the periodic synthetic IDs of the fp32 E2E
case it reaches 0.84 for one sequence, so the FP8 E2E case uses tokenized
sentences instead.
