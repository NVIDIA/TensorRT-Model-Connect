# Switch Transformer

Native FP32 encoder token features for `google/switch-base-8` at revision
`92fe2d22b024d9937146fe097ba3d3a7ba146e1b`.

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
and execution. Expert overflow, batching, FP16, quantization, and KV caches are
not supported. This slice does not run the decoder or generate text.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/switch_transformers/tests --e2e-model switch_transformers -q
```

Set `TRTMC_SWITCH_TRANSFORMERS_MODEL_DIR`, `TRTMC_BINARY`, and `TRTMC_RUNTIME_ROOT`
to the pinned checkpoint, native CLI, and DSO directory. The E2E compares every
encoder feature with the FP32 Transformers encoder for lengths 1, 5, 13, 32, 64,
5, and a one-token ID-0 request, and checks mapping and invalid requests.
