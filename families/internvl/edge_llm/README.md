# InternVL: optional native Edge-LLM execution

When the installed Model Connect wheel includes a native runner and Edge SDK,
the family uses that SDK. A different SDK on `CMAKE_PREFIX_PATH` cannot
override the wheel's native runner. To select another release, install a
Model Connect wheel built for it, or use a matching standalone Model Connect
builder and runner in an environment without the wheel. For standalone
installations, `CMAKE_PREFIX_PATH` selects the SDK as usual.

The family owns configuration admission, builder argument mapping, bundle
composition, runtime orchestration, and validation. Edge owns complete visual
and language networks. Select the official Edge SDK when building Model Connect.
`TRTMC_ENABLE_EDGELLM=ON` selects 0.12.0 by default. The native SDK must match the executing worker.
Use `--edge-builder-python /absolute/path/to/python` on `trtmc internvl build`
to select compatible wheel- or source-installed tools without changing MC's
Python dependencies. A build does not install anything or cross-compile.

## 0.12.1: SDK, Python builder, and prepared FP8

During the migration, select the native SDK with
`-DTRTMC_EDGELLM_RELEASE=0.12.1`. Install the matching Python builder in
a separate environment. For example, use
`python -m pip install 'tensorrt-edgellm[builder]==0.12.1'` and install
the TensorRT Python bindings matching the SDK. Model Connect probes its
current Python interpreter by default. To use a different environment,
pass its absolute interpreter path to `--edge-builder-python`. The wheel
includes Python tools and native runtime libraries, not the C++ development
headers and static libraries. On the original InternVL3-1B FP16
checkpoint, this wheel and the source-built SDK produced an Edge bundle
that matched the independent FP32 image and text token IDs on SM80.

Original InternVL3 HF FP16 and published group128 GEMM AWQ checkpoints use
the direct builder. AWQ needs a native SDK built with all INT4 kernels
(`TRTMC_EDGELLM_ALL_KERNELS=ON`) and a builder environment with PyTorch
for the original tensor-only shards. Leave `--quantization` unset on a
published AWQ checkpoint to preserve its packed values. Python callers
explicitly requesting `int4_awq` also use the same weights on native
fallback. A conflicting explicit weight format is rejected.
InternVL3.5 HF FP16 and prepared ModelOpt FP8 checkpoints
use the ONNX flow: enable `TRTMC_EDGELLM_ONNX=ON` and install the release's
`onnx` extra in the matching builder environment (Transformers 5.17.0).
Keep Model Connect's reference environment separate.

For prepared static FP8, pass the HF-native checkpoint **with its calibrated
decoder weights and scales**, not the original dense checkpoint. Vision,
the output head and the KV cache remain dense. The native TensorRT fallback
consumes the same packed decoder weights and scales without ONNX or
recalibration. This differs from native self-quantization of an original
checkpoint.

Measured results below use batch 1, TP1, context 4096, the vehicle image
and the raw continuation. The raw-text NED limit is 0.15.

| Checkpoint and format | Result on these two inputs |
| --- | --- |
| InternVL3 1B/2B and InternVL3.5 1B/2B/4B/8B, FP16 | Edge and native passed both checks. |
| InternVL3-14B, FP16 | Edge and native on SM100 passed both checks. |
| InternVL3.5-14B, FP16 | Edge on SM103 and the native fallback on SM80 passed both checks. The SM80 Edge build hit the allocation limit below. |
| InternVL3-8B, FP16 | Edge passed both. Native matched the image but missed raw text (NED 0.500). |
| Published InternVL3 1B/2B/8B/14B, group128 AWQ | Both backends passed against each checkpoint's own dequantized FP32 reference. Native 8B raw text passed at NED 0.147; it was not token-exact. |
| InternVL3 1B/2B/8B and InternVL3.5 1B/2B/4B/8B, prepared FP8 | Edge passed the decoded image and visual-health checks, but raw text failed. Native passed both except InternVL3-2B raw text (NED 0.361). |

For InternVL3.5-14B FP16 at context 4096, the 0.12.1 ONNX decoder builder
requested one 51,468,871,936-byte allocation on x86-64 SM80 with CUDA 13.3
and TensorRT 11.4.0.106. When total GPU memory is below that allocation on
this profile, Model Connect warns and tries native TensorRT. This is a
lower bound for this build, not a minimum VRAM claim for other profiles.

With prepared FP8, both 14B checkpoints passed the Edge image check but
returned only ` Paris` on the raw prompt. Text NED was 0.844
for InternVL3 on SM103 and 0.872 for InternVL3.5 on SM120. The official
Edge runner reproduced both on the same engines. The native fallbacks for
InternVL3 on SM100 and InternVL3.5 on SM120 passed both checks using the
corresponding prepared weights; image and raw token IDs were exact.

The official runner reproduced the raw-text issue on the original 1B FP8
engine: prefill logits were finite, but every logit was NaN at the first
decode step. The ONNX route stays runnable; successful execution is not an
accuracy pass. Regular GPU results do not qualify the separate Safety SDK.

## 0.12.0 image and decoder profiles

The original InternVL3 HF checkpoint uses the direct LLM and visual builder.
The visual profile keeps the source processor's patch limits and reserves
space for the thumbnail. It does **not** reduce the source to a single tile to
fit a short text context. An image that needs 1817 prompt tokens cannot run
in a 384-token native KV cache.

For the original 1B, 2B, 8B and 14B models, at FP16, batch 1, TP1 and context 4096,
both real backends returned the two independent FP32 reference IDs on the
owning vehicle-color question. The official processor uses seven tiles for
this image. The Edge feature helper observed all 1792 visual tokens (not
just a matching answer on a one-tile input). Native visual health also passed.
The 8B result also passed its owning frozen-golden comparison. These results
do not qualify other sizes or weight formats.

Nested Qwen3 checkpoints in the InternVL3.5 family have per-layer Q/K
normalization. The 0.12 direct graph for the 1B original produced an unrelated
answer despite decoding successfully; the native route matched HF FP32.
This family selects the official ONNX exporter for that topology. Configure
`TRTMC_EDGELLM_ONNX=ON` and select Python with the release's ONNX tools.
ONNX here is an **Edge** preparation path, not the native MC fallback. The 1B,
2B, 4B and 8B originals each passed that exporter, both Edge engine builders, and
the C++ runner at FP16, batch 1, TP1 and context 4096. For all four sizes,
both the Edge and native TensorRT runs matched the independent HF FP32 token
IDs on the vehicle-image question. Each Edge vision encoder produced 1792
image tokens. These results do not qualify other checkpoint sizes.

For the InternVL3.5-14B original at the same profile, ONNX export succeeded
on an x86 A100 40 GiB with CUDA 13.4 and TensorRT 11.4.0.106. The Edge
LLM builder then requested a single 45,718,743,296-byte allocation. The
Edge visual builder and decode did not run there. The family warns and
retries the unchanged native request for this measured profile when the
allocation exceeds total GPU memory. The native fallback matched the
independent FP32 answer and passed the image-feature health check.

On a native Linux ARM64 GB300, the same checkpoint and build profile passed
the official ONNX exporter, LLM builder and visual builder with the 0.12
SDK's CTM decode kernels enabled. The Model Connect C++ runner matched the
independent FP32 token IDs on the same vehicle-image question; the visual
encoder produced all 1792 image tokens. This does not change the A100 result
or qualify other prompts and GPU targets.

Prepared AWQ decoders require a native SDK with verified INT4 kernels. Use
`TRTMC_EDGELLM_ALL_KERNELS=ON` with the managed pinned source build. An SDK
can expose the INT4 plugin even when its execution kernels were not compiled.
For published PyTorch `.bin` checkpoints, the Edge Python environment also
needs PyTorch. Leave `--quantization` unset to use the checkpoint’s AWQ format.
The prepared InternVL3 1B, 2B, 8B and 14B AWQ checkpoints each matched the independent
FP32 reference on the same vehicle-image case, using the direct INT4 v2
builder with all native kernels. The native fallback also matched, using the
same checkpoint's quantized weights rather than a dense base checkpoint.
This comparison does not qualify other images, plugin versions or model sizes.

The 14B AWQ Edge build and decode passed on a 40 GiB A100. The native
TensorRT builder could not allocate 29,535,502,976 bytes on that GPU; the
same native request passed on a 48 GiB RTX A6000. This is an observed
build-memory limit, not a minimum-memory guarantee or an SM restriction.

## Historical 0.11 scope and setup

Original-source InternVL3 HF checkpoints and documented group128 AWQ decoders
with the recorded dense Qwen2 text
and 448-pixel vision configurations enter this route. The admitted InternVL3.5
HF Qwen3-backed configurations use the ONNX flow described below; this does not
add standalone Qwen3 support or qualify untested InternVL3.5 checkpoints. Compute is FP16,
batch size and tensor/context parallelism are one. The 1B/2B/8B configurations
route on native x86 SM80; 14B routes on native x86 SM120. The recorded InternVL3-2B AWQ control also runs on SM120. The SM86
InternVL3.5-14B attempt is capacity-blocked, not qualified. Other quantization
formats, multiple-image public requests and speculative decoding are not
qualified by this change.

The existing native builder remains the default for requests outside this
map. If Edge preparation fails, the family logs a warning and retries the
unchanged native request once. Publication errors never retry into a different
backend. Runtime loading dispatches on the family-owned Edge bundle marker.

### 0.11 build and runtime

Enable the generic optional SDK with `TRTMC_ENABLE_EDGELLM=ON`, build it on the
executing GPU, and expose its installation through `CMAKE_PREFIX_PATH`.
The installed package must match the pin, SM, CUDA, and TensorRT identity.
The family-owned `trtmc internvl build` command uses the existing CLI protocol.
The builder prefers the active Python interpreter when its installed Edge0.11.0
wheel and TensorRT match the native SDK; otherwise it uses the SDK source-built
Python environment. It never installs dependencies during model builds. The
wheel does not replace the separately provisioned native headers and archives.

`edge_llm/builder.py` keeps flow selection inside the family. Qwen2-backed
InternVL3 uses the pinned direct builder with `--components llm,visual`.
Admitted Qwen3-backed InternVL3.5 uses the official ONNX exporter, `llm_build`,
and `visual_build`: the pinned experimental graph omits its Q/K normalization.
This requires `TRTMC_EDGELLM_ONNX=ON` during SDK provisioning. Missing tools or
export/build errors follow the same warned native fallback, not silent offload.
The selected interpreter must import the complete chosen upstream builder.
Both flows preserve visual/language engines, processor/tokenizer metadata and
chat templates. The experimental flow also preserves the original checkpoint
needed by its external-weight API. ONNX outputs contain their own weight
sidecars; original checkpoint weights are neither staged nor bundled again.
ONNX output that unexpectedly declares checkpoint-backed bindings is rejected.
The family C++ adapter uses the installed Edge runtime API; it does not
implement either model graph.

One public RGB image uses a 448-pixel tile and 256 visual tokens. The visual
profile retains 256 tokens per image and an aggregate token budget derived
from the requested context. That also permits the original Edge two-image
reference workload; it does **not** expand the Model Connect single-image API.
Edge owns preprocessing, normalization, visual inference, and token expansion.

Requests retain the existing public greedy-generation controls and context
limits. Unsupported controls are rejected rather than silently ignored.
Text-only generation and image-bearing generation share a persistent Edge
runtime. Quantization is never inferred from a filename or applied implicitly.

## Recorded 0.11.0 qualification

Nine exact profiles passed installed Model Connect single-image checks in the
local 0.11 rollout, using the unchanged owning semantic/NED criteria:

| Checkpoint (OpenGVLab) | Source weights | Native SM | Recorded result |
| --- | --- | --- | --- |
| InternVL3-1B-hf | Original | 80 | Pass |
| InternVL3-2B-hf | Original | 80 | Pass |
| InternVL3-8B-hf | Original | 80 | Pass |
| InternVL3-14B-hf | Original | 120 | Pass |
| InternVL3_5-1B-HF | Original | 80 | Pass |
| InternVL3_5-2B-HF | Original | 80 | Pass |
| InternVL3_5-4B-HF | Original | 80 | Pass |
| InternVL3_5-8B-HF | Original | 80 | Pass |
| InternVL3-8B-AWQ | Group128 INT4 AWQ decoder / original vision | 80 | Pass |

These prior native Linux x86_64 results use TensorRT 11.1.0.106 / CUDA13.3,
FP16 compute and TP1/batch1. They are not new-PR-head GPU/CI results or proof
of all contexts, images, prompts or devices. Direct Edge and independent
references were compared during the rollout; no 0.10 receipt is promoted to
0.11 evidence. The original 14B and AWQ8 canonical image cases achieved NED0.

All thirteen catalog checkpoint IDs were attempted. AWQ1B/2B/14B execute but
fail image quality; InternVL3.5-14B remains capacity-blocked as detailed below.
Those failures do not invalidate the nine passing profiles or become passes
because the underlying commands exit successfully. Quality-only failures remain
runnable. Native TP2/TP4 manifests are not additional Edge qualification.

Successful heavyweight bundles/checkpoints were retired after preserving compact
receipts. Fresh end-to-end replay requires restoring the exact inputs and
rebuilding; source or syntax checks are not substitutes for that replay.

## Existing image-health test

Edge has no visual-feature dump CLI. The test-only
`internvl_edge_vision_features` executable therefore calls the pinned
`MultimodalRunner` API and copies its actual FP16 output to a temporary file.
It contains no generation driver and is built only when both
`TRTMC_BUILD_TESTS` and the optional Edge package are enabled.

The existing `tests/vision_oracle.py` selects this helper for Edge bundles.
It streams visual/checkpoint sections into temporary storage instead of loading
checkpoint weights into Python memory. Native bundles continue to use their
existing `vision.plan` path. `TRTMC_RUNTIME_ROOT` must point at the build tree
containing the helper and matching plugin.

The owning E2E still requires nonempty, finite, nonzero features and then runs
its existing generation-quality comparison. No thresholds were weakened and no
new test framework was introduced. The standalone cosine contract remains
unchanged; a health assertion alone is not a claim of HF feature parity.

Ordinary builds without an installed optional Edge SDK select native without a
warning. Malformed or incomplete installed packages still retain diagnostics and
warn before native fallback. Temporary checkpoint/engine staging uses the bundle
output directory filesystem (choose a scratch-backed output), not system /tmp.

## Declared build command

This family uses the existing cli.json protocol introduced in #1310. The family
owns its declaration, typed inputs and Python handler. The handler adapts those
inputs to the unchanged builder API, preserving native/Edge dispatch and bundle
publication. The legacy flat build command remains available for its existing
ordinary options; new family options use `trtmc internvl build`.
Help is offline and does not need a local checkpoint. No shared parser hook or
family registry entry is added.

AWQ checkpoints additionally require `TRTMC_EDGELLM_ALL_KERNELS=ON` in the
native SDK configuration. The default ONNX INT4 plugin needs the native
INT4 kernel group; enabling ONNX tools alone does not provide those kernels.

## Failure triage for 0.11.0

Execution availability is not a quality qualification. The recorded AWQ 1B,
2B, and 14B image-answer quality failures remain executable through the ONNX
adapter. Their existing numerical and semantic gates are unchanged; allowing
execution does not mark those tests as passing.

The original InternVL3.5-14B FP16/context384 profile has a recorded ONNX build
allocation failure with TensorRT 11.1.0.106. The family rejects that exact
profile when the device has less total memory than the observed single
49,913,047,296-byte allocation, before launching a known-failing Edge build.
The unchanged request then attempts the native Model Connect builder. The
Edge allocation bound is not applied to that different native graph. This is
a necessary lower bound for Edge, not a sufficient
memory estimate. Larger devices are not rejected simply because a smaller
device of the same architecture failed. The completed SM86 retry also failed,
as recorded below; it is not a qualified profile.

Other unexpected preparation failures retain the existing warned native
fallback. Missing interfaces are not implemented by silently dropping inputs.

The native-target Edge SM86 48 GiB retry also failed: TensorRT requested a single
52,849,060,096-byte allocation after successful ONNX export. The recorded
FP16/context384 profile is rejected on devices below its observed
SM-specific allocation bound; larger devices are not declared qualified.

### Recorded INT4 backends

The owning `trtmc internvl build` command accepts
`--int4-gemm-plugin-version {1,2}`. Omission retains Edge 0.11's version2
default. Version1 is mapped for the recorded InternVL3-2B AWQ SM80 control;
the same checkpoint's version2 control is also executable on SM120.
These controls failed the unchanged image-quality gate, not build/inference.
Selecting a backend never waives that gate or qualifies a new profile.
The option is not silently discarded into a native/non-AWQ fallback.

### Native decoder fallback

Native TP1 builds use the family's TensorRT Python graph builder to emit one
decoder engine with prefill and decode optimization profiles. The family C++
runtime creates both contexts from the same engine, instead of loading two
independent copies of the decoder weights. Older split-engine bundles remain
readable. Neither graph construction nor execution uses ONNX or Edge-LLM.

The former native SM/TRT-specific capacity blacklist is removed. A previous
14B failure while loading the second decoder engine does not establish the
memory requirement of this new layout. Actual available memory still matters;
the change does not qualify 14B or guarantee it fits a particular device.
InternVL3-2B FP16/context384 passed the existing native image-health and HF
output-parity test with the single-engine layout on SM80.

Published group128 GEMM AWQ checkpoints now have a native checkpoint-loading
path, including their original tensor-only PyTorch shards and vision/projector
names. Install the owning `families/internvl/requirements.txt` dependencies;
PyTorch 2.10.0 or newer is required for the restricted `weights_only=True`
checkpoint loader and memory mapping. Older versions are affected by
[GHSA-63cw-57p8-fm3p](https://github.com/pytorch/pytorch/security/advisories/GHSA-63cw-57p8-fm3p). It reconstructs the same quantized weight values for ordinary TensorRT
matmuls; it does not replace the checkpoint with unquantized source weights.
This representation requires more memory than packed INT4 and does not promise
Edge INT4-kernel performance. No AWQ CUDA kernel or ONNX conversion is introduced.

The InternVL3-2B-AWQ FP16/context384 native image case on SM80 matched the official
source model in FP32 with upstream AutoAWQ dequantization: all 196 packed decoder
projections matched exactly, output token IDs matched, text NED was zero, and
visual feature cosine was 0.99995. Existing owning comparison gates were unchanged.
This result does not qualify every AWQ checkpoint, context length, or device.
InternVL3_5-1B-HF FP16/context384 also passed native image-health and the existing
single-image workload against HF FP32 on SM80, with exact output-token equality
and NED zero. This is an exact-checkpoint result, not catalog-wide qualification.

The native loader also preserves InternVL3.5 Q/K normalization weights, merges
original nested decoder metadata even when the root has a hidden size, and maps
the original projector as LayerNorm before its first linear layer. Native image
normalization now matches the published ImageNet statistics. Instruction-tokenizer
EOS takes precedence over a stale base-decoder end-of-text token.


### Publication scope

The native follow-up preserves current image tiling, prompt framing, and
serialized-plan lifetime fixes. TP1 uses one dual-profile decoder plan; both
contexts share its engine weights. Historical split bundles are still readable.
The retained checkpoint results above predate the current main revision and its
tiling changes; fresh exact-head CI is required. A smaller decoder representation
does not by itself qualify the previously capacity-blocked 14B configuration.
The numerical gates, quality-only failure admission and explicit Edge plugin
selection policy are unchanged.
