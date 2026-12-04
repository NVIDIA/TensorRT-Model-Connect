# EmbeddingGemma2 text embeddings

This family builds the independent text backbone of
[`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2/tree/914f7f89142e33e77833254d9c9b90c3cef7303b)
into an `embedding` bundle. It exposes the native `TextToEmbedding` Task with
768-dimensional mean-pooled, L2-normalized vectors. Query input receives
`task: search result | query: `; document input receives `title: none | text: `;
default input receives no prefix. BOS/EOS come from `tokenizer.json`, including
for empty text. Inputs exceeding engine capacity fail without truncation.

The scoped implementation supports unpadded single inputs, TP1/CP1, FP32 and
BF16, and a capacity of 2 to 8192 tokens including prefixes and special tokens. FP16 is
rejected, as documented by the publisher. `--quantization fp8` (with BF16) builds the FP8 variant described below. It
does not implement image, audio, video, batching or retrieval indexing. Modality placeholder
tokens are rejected by the text runtime. No compatible multimodal Task is
advertised. Engine output must be finite FP32 token features with the configured
embedding dimension; invalid or zero-norm pooled vectors fail explicitly.

The bidirectional graph owns local/global attention, layer-specific head sizes,
Q/K/V normalization, projection-only per-layer inputs and saved layer scalars.
Only `language_model.*` tensors are loaded from single or sharded safetensors;
vision and audio tensors remain outside the engine. TensorRT performs all GPU
lowering. The family-local BPE implementation originates from the repository's
Gemma tokenizer at upstream `d79aaae87fd0b28af55e3e27f877ed4c40f28619`, with empty
text framing corrected here.

## Validation

`python -m pytest families/embeddinggemma2/tests -q` runs checkpoint shape,
option, weight-loader and graph tests. Native CTests exercise the real pipeline
and tokenizer without an engine. The graph test double evaluates actual network
operations on NumPy arrays; BF16 dtype metadata is tested, but BF16 rounding or
TensorRT execution is not simulated. The optional tiny FP32 reference test uses
the unmodified official Transformers text model.

The project pins Transformers 5.2.0, which predates this model. The family declares
its pinned official reference in `requirements.txt`; Community GPU CI installs it
in the selected family's container before unit and E2E tests. For a manual run,
install it in a separate environment:

```sh
python -m venv --system-site-packages /tmp/embeddinggemma2-reference
/tmp/embeddinggemma2-reference/bin/python -m pip install \
  -r families/embeddinggemma2/requirements.txt
export TRTMC_EMBEDDINGGEMMA2_REFERENCE_PYTHON=/tmp/embeddinggemma2-reference/bin/python
```

For GPU qualification, cache the checkpoint at the revision above and configure
`TRTMC_RUNTIME_ROOT` and `TRTMC_NATIVE_BUILD_DIR` for the built runtime. An
explicit `TRTMC_EMBEDDINGGEMMA2_MODEL_DIR` can select a local checkpoint, whose
revision the operator must record. Then run:

```sh
python -m pytest families/embeddinggemma2/tests/test_e2e.py \
  --e2e-model embeddinggemma2-text-bf16 -q
```

The three role cases build the bundle, execute the native C++ SDK consumer, and
compare its output against the official model with unused towers disabled.
`embeddinggemma2-text-fp32` provides the corresponding explicit FP32 cases and
`embeddinggemma2-text-fp8` the FP8 query and document cases.
Selected cases fail if CUDA, cached weights, native tools, or the reference
environment are missing. The reference interpreter defaults to the current Python;
the optional variable above selects a separate interpreter. Both require
CUDA-enabled PyTorch and the pinned official source, checked before reference
inference. GPU engine/checkpoint correctness
is qualified only for the role, precision and capacity of cases that pass;
performance requires separate measurements. Selected cases retain native and
reference vectors, thresholds and source revision under
`$TRTMC_E2E_ARTIFACT_DIR/evidence/embeddinggemma2/<case>/evidence.json`.

The shape fixture records only text configuration and safetensors header shapes
from the pinned publisher checkpoint. It contains no model weights or tokenizer
assets. Publisher weights are Apache-2.0; downloaded assets are not redistributed
by this family.

## FP8 quantization

`--quantization fp8` self-quantizes the attention and MLP projections of the
original BF16 checkpoint at build time; it requires `--precision bf16`. The
default build stays unquantized. The gain is a 21% smaller plan; speed is 0.88x
to 1.01x of BF16 and retrieval quality is unchanged (SciFact nDCG@10 0.8412 to
0.8415 vs BF16 0.8425 and Transformers fp32 0.8409). On TensorRT 11.1 the FP8
build fails on B200 (a TensorRT 11.1 problem, see below); use TensorRT 11.4.

Supported checkpoint: `google/embeddinggemma-2` at
`914f7f89142e33e77833254d9c9b90c3cef7303b` (manifest revision). Another
checkpoint fails the FP8 build with a clear error until its scales are
calibrated with `calibrate_fp8_scales.py`; an already quantized checkpoint and
other precisions are refused. No ModelOpt FP8 or NVFP4 checkpoint exists (the
public quantized repositories are GGUF, MLX, LiteRT, ONNX and a W4A16 export).

### Recipe

No official FP8 config exists for this model. The recipe follows the ModelOpt
guidelines for small text encoders: every attention and MLP linear in FP8
W8A8. Every quantized projection is built as Quantize(FP8) -> Dequantize(BF16)
-> MatMul, with an FP8 weight constant.

| Choice | Decision |
|---|---|
| Quantized | q, k, v, o, gate, up, down of all 24 layers (168 projections). The attention is an explicit matmul with fp32 softmax, so `o_proj` builds in FP8 on TensorRT 11.4. |
| BF16 | embedding table, per-layer-input projections, norms, `embedding_projection` |
| Weight scale | per tensor, amax / 448, at build time |
| Activation scale | static, per tensor, ModelOpt 0.46.1 `FP8_DEFAULT_CFG` (max calibration) on the official model in BF16, scale = amax / 448 |
| Calibration data | 512 texts of `sentence-transformers/natural-questions` rows 0 to 255: 256 questions (query prefix) and 256 Wikipedia passages (document prefix) |
| Outlier rule | a scale above 20x the median of its kind is stored as `null` and stays BF16; none found (largest ratio: `down_proj` 4.4x) |
| Dequantize type | BF16 (the engine type; no overflow, no NaN) |
| Scale table key | model config plus a weight fingerprint; a missing scale is a build error |

Held-out quality data (not used for calibration): SciFact (BEIR) 300 test
queries and 5183 corpus documents (title and text, truncated to 256 tokens),
plus 200 natural-questions passages (rows 50000 to 50199, default role): 5683
inputs. Reference: the official Transformers model at the revision above,
mean pooling and L2 normalization as the runtime does.

### Speed and size (TensorRT 11.4, ms)

CUDA graph replay, median of 9 interleaved rounds of 100 runs; capacity 256 for
8 to 256 tokens, capacity 2048 for 512 to 2048 tokens. Ratio = BF16 time / FP8
time.

| Tokens | B200 BF16 | B200 FP8 | B200 ratio | B300 BF16 | B300 FP8 | B300 ratio |
|---|---|---|---|---|---|---|
| 8 | 1.463 | 1.532 | 0.96x | 1.366 | 1.385 | 0.99x |
| 32 | 1.599 | 1.659 | 0.96x | 1.496 | 1.513 | 0.99x |
| 128 | 2.227 | 2.277 | 0.98x | 2.109 | 2.129 | 0.99x |
| 256 | 3.266 | 3.283 | 0.99x | 3.075 | 3.098 | 0.99x |
| 512 | 2.556 | 2.868 | 0.89x | 2.409 | 2.733 | 0.88x |
| 1024 | 3.779 | 4.034 | 0.94x | 3.652 | 3.741 | 0.98x |
| 2048 | 5.560 | 5.759 | 0.97x | 5.348 | 5.308 | 1.01x |

Plan size (capacity 256): BF16 524.2 MiB, FP8 414.8 MiB (B200) and 413.5 MiB
(B300), -21%. The plan is launch and attention bound (639 layers per call in
BF16); the projection GEMMs are small (K = 512 or 2048), so FP8 GEMMs save
little and the Quantize layers cost about as much. The BF16 embedding table
(262144 x 512, 256 MiB) is half of the plan and is not quantized.

### Quality (TensorRT 11.4, 5683 held-out inputs)

| GPU | Build | Cosine vs Transformers fp32, mean / 1st percentile / min | SciFact nDCG@10 | Top-10 overlap | Top-1 agreement | Non-finite |
|---|---|---|---|---|---|---|
| - | Transformers fp32 | - | 0.8409 | - | - | 0 |
| B200 | BF16 | 0.99997 / 0.9999 / 0.9997 | 0.8425 | 97.8% | 99.3% | 0 |
| B200 | FP8 | 0.99870 / 0.9963 / 0.9908 | 0.8415 | 92.4% | 97.3% | 0 |
| B300 | BF16 | 0.99997 / 0.9999 / 0.9997 | 0.8425 | 97.8% | 99.3% | 0 |
| B300 | FP8 | 0.99871 / 0.9963 / 0.9880 | 0.8412 | 92.9% | 96.3% | 0 |

Top-10 overlap and top-1 agreement are against Transformers fp32 retrieval.
Retrieval quality is unchanged; the neighbor lists change more than with BF16
(92% to 93% vs 98% top-10 overlap).

Scale sensitivity (5683 inputs): all activation scales x0.1 breaks the model
(mean cosine 0.57, nDCG@10 0.00); x0.3 gives mean cosine 0.934 (minimum
0.81) and x0.5 0.988; x3 stays as good as the calibrated
scales (mean cosine 0.99871, nDCG@10 0.8405 to 0.8437), because e4m3 only loses
resolution near zero.

The premerge cases `embeddinggemma2-text-fp8-query` and
`embeddinggemma2-text-fp8-document` build the FP8 bundle, run the native
consumer and require cosine at least 0.99 and L2 distance at most 0.1 to the
official BF16 model (measured on B300: cosine 0.9993, L2 0.037). Builds with
all activation scales x0.1, x0.3 or x0.5 fail them (cosine 0.65, 0.94 and
0.986); x3 passes (0.9992).

### TensorRT 11.1

- B300: FP8 builds; mean cosine 0.99856 (1500 inputs), no non-finite output.
- B200: every FP8 build fails (`Error lowering to NVVM` on an `arith.divf`,
  then `autotuner ... Must have costs` for the fused dual GEMM) for both
  capacities. BF16 and fp32 build. This is a TensorRT 11.1 problem on B200;
  TensorRT 11.4 builds.

### NVFP4 (not tried)

NVFP4 was not built. The projections are not bound by weight reads (K = 512 or
2048, 125M parameters in GEMMs; the plan is launch and attention bound), FP8
GEMMs already give no speed, and NVFP4 adds a dynamic activation-quantize
kernel per projection. The plan size would still be dominated by the BF16
embedding table.

### Found on the way

No problem on main was found.

### When to revisit

- A TensorRT release that lowers the per-layer launch cost or fuses the
  Quantize into the preceding norm, so the FP8 GEMM gain shows.
- Batch support above 1, where the projection GEMMs grow.
