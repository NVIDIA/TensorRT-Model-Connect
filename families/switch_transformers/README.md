# Switch Transformer

Native encoder token features for `google/switch-base-8` at revision
`92fe2d22b024d9937146fe097ba3d3a7ba146e1b`, built in fp16 by default
(`--precision fp32` builds the FP32 engine).

The task is `text_to_token_features`. The family owns the shared embedding,
12 encoder layers, unscaled attention with first-layer relative-position bias,
RMS pre-normalization, alternating dense and eight-expert ReLU feed-forward
layers, and final RMS normalization. Routing retains the winning expert's
softmax probability without renormalizing it to one. Ties select the first
expert, matching the reference. The graph follows the declared Transformers
encoder's dataflow, including its first-block-only position bias.

Supply one pretokenized sequence. Every supplied ID participates in attention,
including ID 0; no padding is inferred. The default dynamic profile covers
1–64 tokens. The build profile cannot exceed the checkpoint's expert capacity,
so every valid request fits even if all tokens route to one expert. The native
graph expresses all expert branches and routing masks; TensorRT owns lowering
and execution. Expert overflow, batching, quantization, and KV caches are not
supported. This slice does not run the decoder or generate text.

## Precision

In fp16 the embedding, projections, attention and experts run in fp16. The
residual stream and every RMS norm stay float32, the router reads the float32
norm output and runs in float32 as the checkpoint declares (`router_dtype`), and
the features leave the engine as float32, so the runtime and the bundle format
are the same for both precisions. The ReLU feed-forward output reaches about
3.9e4 on WikiText-2 text, close to the fp16 limit of 65504: the fp16 build
divides its input by 8 before the output GEMM and multiplies the float32 result
back (exact, 8x headroom).

TensorRT 11.5.0.63, engine GPU time per call (median), batch 1, default profile:

| Tokens | B200 FP32 | B200 fp16 | B300 FP32 | B300 fp16 |
|---|---|---|---|---|
| 16 | 1.67 ms | 0.54 ms | 1.66 ms | 0.66 ms |
| 64 | 2.17 ms | 0.58 ms | 2.17 ms | 0.66 ms |

The plan shrinks from 1176 to 589 MiB. Against the FP32 Transformers encoder on
128 held-out WikiText-2 test passages (96 of 64 tokens, 32 shorter; 7281 token
rows), relative L2 per token row:

| Build | median row | rows above 0.1 | worst row | lowest cosine |
|---|---|---|---|---|
| FP32 engine | below 0.0001 | 0 | 0.0001 | 1.0 |
| fp16 engine, B200 | 0.0031 | 39 | 0.52 | 0.87 |
| fp16 engine, B300 | 0.0033 | 44 | 0.70 | 0.82 |
| PyTorch fp16, float32 router (reference point) | 0.0019 | 19 | 0.50 | 0.89 |
| PyTorch bf16, float32 router (reference point) | 0.018 | 186 | 0.70 | 0.82 |

No output was non-finite. Most rows stay within 0.5%; the few rows far off are
tokens whose top-one expert changes. Routing is a hard choice, so a small
rounding difference in a near tie sends the token through another expert: the
PyTorch fp16 run changes 46 of its 43686 routing choices, bf16 changes 393.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/switch_transformers/tests --e2e-model switch_transformers -q
```

Set `TRTMC_SWITCH_TRANSFORMERS_MODEL_DIR`, `TRTMC_BINARY`, and `TRTMC_RUNTIME_ROOT`
to the pinned checkpoint, native CLI, and DSO directory. The E2E compares every
encoder feature with the FP32 Transformers encoder for lengths 1, 5, 13, 32, 64,
5, and a one-token ID-0 request, and checks mapping and invalid requests. The
FP32 bundle must match elementwise (`atol=0.001`, `rtol=0.0001`); the fp16 bundle
must stay within 0.1 of every feature and keep a cosine of at least 0.999 on
every token row, except that up to two rows per request may take another expert
after fp16 rounding (one routing choice of these requests is a near tie) and then
need a cosine of at least 0.8.

## FP8 study (not shipped)

FP8 was measured and is not offered: every tested recipe loses far more
accuracy than fp16, and the full recipe is slower than fp16 on both GPUs. No FP8
or NVFP4 checkpoint of this model exists, so the weights were self-quantized.

Recipe (no official config exists; the encoder and MoE rows of the team
quantization guidelines): `q`, `k`, `v` and `o` of every attention and `wi` and
`wo` of every dense feed-forward and of every expert (156 projections), FP8 e4m3
weights with one scale per tensor (`amax / 448`) quantized at build time, and a
static per-tensor input scale `max(abs(input)) / 448` from the FP32 Transformers
encoder over 512 WikiText-2 train passages of 8 to 64 tokens (every expert was
reached; no scale was above 20x the median of its kind). `q`/`k`/`v` and the
`wi` of all experts of a layer shared one Quantize; fp16 Dequantize. The
embedding, RMS norms, attention math, the float32 router and the routing stayed
unquantized. The inspector showed the quantized GEMMs with FP8 inputs.

TensorRT 11.5.0.63, engine GPU time per call (median), 16 / 64 tokens, and
quality on the same 7281 WikiText-2 test rows as above (relative L2 per token row
against the FP32 Transformers encoder). The fp16 engine of this table is the same
graph with an fp16 residual stream, built in the same job:

| Build | B200 | B300 | Plan | median row | rows above 0.1 |
|---|---|---|---|---|---|
| fp16 | 0.54 / 0.58 ms | 0.67 / 0.67 ms | 589 MiB | 0.003 | 31 to 45 |
| FP8, all 156 projections | 0.66 / 0.66 ms | 0.96 / 0.96 ms | 323 MiB | 0.152 | 7139 |
| FP8, feed-forward only | 0.62 / 0.62 ms | 0.66 / 0.65 ms | 349 MiB | 0.083 | 2051 |
| FP8, attention only | 0.53 / 0.57 ms | - | 562 MiB | 0.129 | 6689 |
| FP8 without `wo` | 0.51 / 0.55 ms | 0.47 / 0.47 ms | 442 MiB | 0.145 | 7081 |
| FP8 without the experts | 0.51 / 0.55 ms | - | 536 MiB | 0.148 | 7119 |

No output was non-finite. The loss is not a TensorRT problem: the same Quantize
and Dequantize applied to the PyTorch encoder gives the same median row error
(0.153), with FP8 weights alone 0.120 and FP8 inputs alone 0.103. One scale per
tensor does not fit this checkpoint's weight and activation ranges. NVFP4 was
not tried: it is lossier than FP8, and at 64 tokens the engine is not bound by
weight reads.
