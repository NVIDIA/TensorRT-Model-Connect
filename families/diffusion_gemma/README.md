# DiffusionGemma

This family owns `google/diffusiongemma-26B-A4B-it` text continuation, including
its causal encoder, bidirectional block denoiser, shared checkpoint weights,
self-conditioning, and entropy-bound sampler. The initial checkpoint revision
is `f7f5b7f5fa82ffc52addd066915886d497f5517b`.

The build uses FP32 compute with the original checkpoint weights, batch size 1,
tensor parallel size 1, and context parallel size 1. The default sequence
capacity is 512 tokens, shared by the prompt and complete output canvases.
Every canvas contains 256 tokens. As in the official
implementation, the generation budget rounds up to a complete canvas and output
ends at the first configured EOS token.

The public builder accepts FP32 only; BF16 builds are not supported. The
optional `--quantization fp8` build is described in
[FP8 quantization](#fp8-quantization); the default stays `none`.

## Build

Prepare the native development environment using the repository's
[source build instructions](../../website/docs/getting-started/source-build.md).
From the checkout root:

```bash
PYTHONPATH=core/builder:. python3 -m tensorrt_model_connect build \
  google/diffusiongemma-26B-A4B-it \
  --revision f7f5b7f5fa82ffc52addd066915886d497f5517b \
  --precision fp32 --max-sequence-length 512 \
  --output /tmp/diffusiongemma-26b-a4b-fp32-512.bundle
```

The bundle contains 62 engines: embedding/self-conditioning, 30 QKV stages,
30 attention/feedforward stages, and output/soft-conditioning. Its family-owned
`runtime.json` declares format version 2 and the `qkv_layer` engine layout.
For layer `i`, `qkv_i.plan` materializes normalized FP32 query, key, and value
tensors, with RoPE applied to the query and key. `layer_i.plan` consumes all
three tensors to perform attention and feedforward computation. These used
bindings preserve the chosen activation boundary before attention and form
the execution dataflow. TensorRT owns lowering and tactic selection within
each stage.

Both stages execute through the public backend interface, while the native
Task contract stays unchanged. The runtime releases each stage module after
copying its outputs, preserving the encoder caches independently of engine
residency. Embedding and output modules follow the same lifetime, including
between denoising steps. The expert graph evaluates the expert axis with shared
token inputs and gathers selected activations, rather than replicating expert
weights for every routed token. This computes unselected expert activations
as well, trading extra arithmetic for bounded intermediate storage. The
selected outputs retain the router's top-k order and FP32 weighted reduction.
Use a GPU with enough memory for the compiled layer profiles.

The native primary task is `text_continuation`, exposed through the public
`trtmc::TextContinuation` SDK interface. Its prefix can be text or token IDs.
For instruction requests, apply the checkpoint's chat template before passing
the prefix. Runtime configuration accepts `max_new_tokens` and `seed`.

Returned text contains the answer outside the checkpoint's thought-channel
blocks. The raw generated token IDs retain those blocks, including the empty
thought channel that can appear when thinking is disabled, as described in the
[checkpoint's thinking-mode documentation](https://huggingface.co/google/diffusiongemma-26B-A4B-it/blob/f7f5b7f5fa82ffc52addd066915886d497f5517b/README.md#2-thinking-mode-configuration).

## FP8 quantization

`--quantization fp8` quantizes the original BF16 checkpoint while each layer
engine is built. The recipe follows NVIDIA's published NVFP4 export of this
checkpoint (`nvidia/diffusiongemma-26B-A4B-it-NVFP4`), which quantizes only the
routed experts:

| Part | FP8 build |
| --- | --- |
| Packed expert gate/up and down weights (96% of the weights) | FP8 E4M3, one scale `amax / 448` per packed weight |
| Expert inputs | FP8 E4M3 with a calibrated scale, per-row rescaling, and rounding correction |
| Attention, shared MLP, router, embeddings, norms, self-conditioning | build precision (FP32) |

The static input scales are in
[fp8_activation_scales.json](fp8_activation_scales.json). They are taken from
the `input_scale` tensors of the published NVFP4 checkpoint (`6 x` the NVFP4
scale, the largest over the experts of a layer); see
[calibrate_scales.py](calibrate_scales.py). Before quantization, a row whose
maximum magnitude exceeds the calibrated range is divided by the smallest
power of two that brings it into range. The builder quantizes the row and its
rounding residual separately, multiplies both by the same packed expert
weights, and restores the scale after adding the two products. The builder
refuses another model config, another checkpoint, and an already quantized
checkpoint.

One scale per packed `[experts, out, in]` weight is required: with one scale
per expert, TensorRT 11.5 does not fuse the per-axis Dequantize into the FP8
GEMM and dequantizes the weights on every call, which is slower than FP32.

```bash
PYTHONPATH=core/builder:. python3 -m tensorrt_model_connect build \
  google/diffusiongemma-26B-A4B-it \
  --revision f7f5b7f5fa82ffc52addd066915886d497f5517b \
  --precision fp32 --quantization fp8 --max-sequence-length 512 \
  --output /tmp/diffusiongemma-26b-a4b-fp8-512.bundle
```

Measured with TensorRT 11.5.0.63 before per-row rescaling and rounding correction.
"Request" is the median wall time of three
interleaved runs of the Paris instruction request (one 256-token canvas) through
the native C++ Task API. Quality compares the two fixed decoder canvases of the
E2E case with the official FP32 model (KL is the mean of
KL(reference || engine) over the canvas tokens, worst step).

| GPU | Build | Bundle | Request | Speedup | Encoder cache rel. RMS | Logits rel. RMS | Mean KL | Argmax |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B200 | none | 99.7 GiB | 230 s | 1.0x | < 1e-5 | 0.134 | 4.4e-5 | 100% |
| B200 | fp8 | 35.9 GiB | 86 s | 2.7x | 0.080 | 0.285 | 1.7e-4 | 100% |
| B300 | none | 99.7 GiB | 280 s | 1.0x | < 1e-5 | < 1e-5 | < 1e-12 | 100% |
| B300 | fp8 | 35.9 GiB | 104 s | 2.7x | 0.080 | 0.277 | 1.7e-4 | 100% |

The reference outputs of this table were computed once, on B300. The B200 FP32
bundle differs from them in the logits only (same token choices).

The runtime loads every stage engine for every denoising step, so a request is
bound by engine loading. In the measurements above, the FP8 layer plans were
3.6x smaller, and the expert GEMM on one layer took 7.2 ms in FP32 and 0.7 ms
in FP8. The `diffusiongemma-26b-a4b-fp8-512` E2E case checks the FP8 bundle
with the thresholds in
[tests/thresholds/diffusiongemma-26b-a4b-fp8-512.json](tests/thresholds/diffusiongemma-26b-a4b-fp8-512.json).

NVFP4 experts (one global scale per packed weight, same experts) were measured
and are not provided: the bundle is 26.6 GiB and the request is 1.3x faster
than FP8 on B200, but the encoder cache error is 2.4x the FP8 error and one
B200 canvas changes a token, which raises the mean KL to 1.0e-2 (60x FP8).

## Validate the exact checkpoint

Build `trtmc`, `trtmc_backend_trt`, `trtmc_model_diffusion_gemma`,
`test_diffusion_gemma_diagnostic`, and `test_diffusion_gemma_sdk_cpp` with
`TRTMC_BUILD_TESTS=ON`. The independent reference uses the official Transformers
commit declared in [requirements.txt](requirements.txt). Prepare this family's
optional dependencies in a dedicated environment; CI installs them in its
family dependency image before running tests. The oracle imports the official
implementation and checks its source revision independently of the family
graph and runtime.

```bash
PYTHONPATH=core/builder:apps/benchmark:. \
TRTMC_BINARY=/absolute/native-build/trtmc \
TRTMC_RUNTIME_ROOT=/absolute/native-build \
TRTMC_NATIVE_BUILD_DIR=/absolute/native-build \
TRTMC_DIFFUSION_GEMMA_MODEL_DIR=/absolute/snapshots/f7f5b7f5fa82ffc52addd066915886d497f5517b \
TRTMC_DIFFUSION_GEMMA_REFERENCE_PYTHON=/absolute/reference-env/bin/python \
TRTMC_E2E_ARTIFACT_DIR=/tmp/diffusiongemma-evidence \
python3 -m pytest families/diffusion_gemma/tests/test_e2e.py \
  --e2e-testcase diffusiongemma-26b-a4b-fp32-512 -q
```

The default E2E builds through the public Python API. Set
`TRTMC_DIFFUSION_GEMMA_BUNDLE` to an existing bundle to reuse a completed build
while retaining the same native/reference comparisons and generation checks.

The checkpoint override must resolve to a snapshot directory named by the
manifest's pinned revision. This checks revision provenance, not the authenticity
of file contents; differently named local directories do not establish pinned
checkpoint qualification.

The oracle compares all encoder K/V tensors, two complete fixed-canvas decoder
logit tensors, and both self-conditioning outputs against the official model.
It also checks that denoising leaves the encoder caches unchanged and runs a
real instruction request through the public C++ Task API. Fixed canvases keep this numerical comparison independent of the
implementations' random number generators. Structured comparison evidence is
recorded under `TRTMC_E2E_ARTIFACT_DIR/evidence/diffusion_gemma/` via
`record_evidence`, while intermediate diagnostic tensors and logs stay under
pytest `tmp_path`.

Compilation and source checks alone establish no inference or parity result.
Qualification requires the complete selected E2E above to pass on the target
hardware.
