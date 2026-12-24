# ColQwen2 retrieval

This family owns `vidore/colqwen2-v1.0-hf`, revision
`ddc07d2317c80f75fc742b7362ee9ad1912908f9`, through the
`IMultiVectorRetrieval` Task and `trtmc retrieve-embeddings`.

The profile supports one 224×224 RGB document image or a text query,
with at most 128 tokens including the published prompt and augmentation tokens.
Raw query text is limited to 16 KiB before tokenization.
It returns every normalized 128-dimensional token vector. The family implements
Qwen2-VL temporal patch projection, spatial rotary vision attention, patch
merging, causal text decoding and projection through TensorRT. CPU preprocessing
and NFC byte BPE belong to this family. Native execution requires no Python.

Queries receive the processor's `Query: ` prefix, ten padding-token augmentation
buffers, and a final newline. Images receive the published visual prompt.
The upstream retrieval forward inserts image features before calling the VLM
with `inputs_embeds`; its default rotary positions are sequential for both modes.
This family follows that published behavior. Larger images, batching, custom
position IDs, sharding and generation are outside the first profile.

## Precision

`bf16` is the default build; `--precision fp32` builds the FP32 engines. A BF16 build keeps
the weights, the residual streams and the matmuls in BF16, computes the normalization
statistics and the attention softmax in FP32, and keeps FP32 engine inputs and outputs.
`fp16` is not qualified: the official model run in FP16 produces NaN.

Measured with TensorRT 11.5 at batch 1 (engine time; a document runs the vision and the
text engine, a query the text engine) and on 200 pages with one query each of
`vidore/docvqa_test_subsampled`, against the official FP32 model:

| Build | B200 document / query | B300 document / query | Engines | Query / document token cosine (mean) | MaxSim score error (mean) |
|---|---|---|---|---|---|
| FP32 | 19.6 / 9.5 ms | 18.2 / 8.6 ms | 8.2 GiB | 1.0000 / 1.0000 | 0.00% |
| BF16 (default) | 3.5 / 1.8 ms | 3.3 / 1.7 ms | 4.1 GiB | 0.9999 / 0.979 | 0.96% |

The BF16 build is 5.6x faster than FP32 on both GPUs. Most of the document error comes
from the vision tower; the official model run in BF16 is further from FP32 (token cosine
0.991 / 0.977, score error 1.9%). Retrieval nDCG@5 on these pages at 224×224 is 0.33 for
the BF16 build and 0.32 for FP32.

## FP8 quantization

`--quantization fp8` (with the default `--precision bf16`) runs the q, k, v, o, gate, up
and down projections of the 28 decoder layers as FP8 GEMMs. No FP8 checkpoint exists for
ColQwen2: the BF16 weights are quantized while the engine is built (one per-tensor scale,
`max(abs(weight)) / 448`) and nothing quantized is stored. The static per-tensor input
scales were calibrated once with `calibrate_fp8_scales.py` (max of the absolute projection
inputs over 64 pages and queries each of `vidore/infovqa_test_subsampled` and
`vidore/arxivqa_test_subsampled`) and are read from `fp8_activation_scales.json`. The
down projections of layers 1 and 26 have input scales more than 20x the median of their
kind and stay BF16. The vision tower, the embeddings and the output projection stay BF16,
as in the public VLM recipes; quantizing the vision tower too gave no speedup (1.71 to 1.69 ms) and a much larger
document error. The default build is unchanged.

Measured as in the precision table (TensorRT 11.5, 200 DocVQA pages and queries, against
the official FP32 model):

| Build | B200 document / query | B300 document / query | Text engine | Query / document token cosine (mean) | MaxSim score error (mean) | nDCG@5 |
|---|---|---|---|---|---|---|
| BF16 (default) | 3.55 / 1.84 ms | 3.26 / 1.63 ms | 2.9 GiB | 0.9999 / 0.979 | 0.96% | 0.327 |
| FP8 | 3.25 / 1.54 ms | 2.93 / 1.32 ms | 1.7 GiB | 0.997 / 0.976 | 1.42% | 0.325 |

FP8 is 1.09x (B200) to 1.11x (B300) faster per document and 1.19x to 1.23x per query,
and the engines shrink from 4.1 to 2.9 GiB. The text plan has 138 FP8 GEMM layers.

```sh
trtmc retrieve-embeddings model.bundle --query "What does this chart show?"
trtmc retrieve-embeddings model.bundle --image document.png
TRTMC_RUNTIME_ROOT=/path/to/native/runtime \
TRTMC_NATIVE_BUILD_DIR=/path/to/native/build \
PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest families/colqwen2/tests --e2e-model colqwen2 -q
```

Point `TRTMC_RUNTIME_ROOT` at the directory containing `trtmc` and the runtime
libraries. Build `colqwen2_e2e` with `TRTMC_BUILD_TESTS=ON` in
`TRTMC_NATIVE_BUILD_DIR`. Set `TRTMC_BINARY` if the executable is stored outside
the runtime directory.

Tests check native preprocessing and query/document tokenization, every loaded
checkpoint parameter, small-model layer outputs, all token vectors, late
interaction scores, repeated requests, invalid requests and both CLI inputs. The FP32
case bounds every element; the BF16 and FP8 cases bound the mean token cosine of queries
and documents and the late interaction scores.
These checks establish implementation parity; they make no dataset retrieval
accuracy or performance claim. The JPEG fixture is a family-local copy of the
repository's CLIP test image.
