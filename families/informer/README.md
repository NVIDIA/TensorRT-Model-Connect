# Informer tourism monthly

This family owns `huggingface/informer-tourism-monthly` at revision
`da30269a25658b3626dda20a94c9bf6b765f1b13`. It implements the
`conditional_time_series_forecast` Task with FP32 TensorRT execution.

The profile accepts 61 univariate historical values, 61 × 2 past time features,
24 × 2 known future time features, and one static category ID in [0, 365].
The time features and category keep their published dataset meanings; callers
provide them explicitly. An optional binary observed mask marks missing values,
which must be represented by zeros. Static real features are unsupported.

The encoder retains observed-value mean scaling, learned category embeddings,
lag features, positional weights, ProbSparse attention, circular convolutions,
batch normalization, ELU and max-pool distillation. A fresh CPU random generator
with seed 0 supplies the published ProbSparse key-sampling draws for every
forecast. These input-independent draws become engine constants. Query sparsity,
top-query selection and context updates execute in TensorRT.

The output is a deterministic 24-step point forecast. Each autoregressive step
uses the original Student-T head's conditional mean as its prediction and feeds
that mean into the next step. This profile does not produce Monte Carlo samples
or a mean over sampled trajectories. The original reference modules validate the
same point-forecast policy. One encoder and 24 decoder-prefix engines retain the
published causal and cross-attention topology without a persistent KV cache.

```bash
python -m tensorrt_model_connect build /path/to/informer-tourism-monthly \
  -o informer.bundle --family informer --task conditional_time_series_forecast \
  --precision fp32 --max-sequence-length 61
trtmc forecast-conditioned informer.bundle --input request.json \
  --runtime-root /path/to/runtime
```

The request JSON contains `past_values`, `past_time_features`,
`future_time_features`, `static_categorical_features`, and optionally
`observed_mask`. Its matrix fields are nested arrays. The response contains 24
`values` and `shape: [24]`. Batching, quantization, image/video options, parallel
sharding, alternative history lengths and KV cache overrides are rejected.
The published legacy weight file is loaded with `torch.load(weights_only=True)`.

Tests compare preprocessing, ProbSparse attention, circular distillation and
conditional-mean decoder stages to the original modules; qualify full-checkpoint
forecasts through the native Task and CLI; and verify repeated requests, missing
observations, feature changes, invalid requests and recovery. The generic CLI
contract also checks that feature matrices and static features arrive intact.

For the E2E test, cache the pinned checkpoint or set
`TRTMC_INFORMER_MODEL_DIR` to its local directory. Set `TRTMC_RUNTIME_ROOT`
to the directory with the native libraries and CLI. Configure the build tree
with `TRTMC_BUILD_TESTS=ON`. If separate from the runtime directory, set
`TRTMC_NATIVE_BUILD_DIR` to that build tree.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest \
  families/informer/tests --e2e-model informer -q
```

## Quantization

FP8 and NVFP4 are not used, and no quantized engine was built or measured on
GPU for this family. The family builds fp32 only, and the FP8 recipes in this
repository run on an fp16 graph, so an fp16 build would come first.

- The checkpoint has about 0.1M weights (a 0.4 MB fp32 file). Width is 32 with
  2 attention heads and feed-forward width 32, in 4 encoder and 4 decoder
  layers.
- The GEMMs are tiny: at most 61 rows of width 32 in the encoder, and fewer
  after each distillation max-pool. The time goes to kernel launches and to the
  many small ProbSparse attention, circular convolution, batch norm and
  Student-T head steps of the encoder and the 24 decoder-prefix engines, not to
  GEMM math or weight reads. FP8 would add Quantize kernels without a GEMM to
  shorten.
- NVFP4: the same holds; 4-bit weights save nothing at this size.
