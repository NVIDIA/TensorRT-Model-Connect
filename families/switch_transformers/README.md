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
