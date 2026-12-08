# Hunyuan Edge integration

When the installed Model Connect wheel includes a native runner and Edge SDK,
the family uses that SDK. A different SDK on `CMAKE_PREFIX_PATH` cannot
override the wheel's native runner. To select another release, install a
Model Connect wheel built for it, or use a matching standalone Model Connect
builder and runner in an environment without the wheel. For standalone
installations, `CMAKE_PREFIX_PATH` selects the SDK as usual.

## Edge 0.12 build

Native-only installations do not include Edge. For an MC installation built
with the optional Edge SDK, keep the matching Edge builder in its own Python
environment and pass it to the family build command. During migration the SDK
default is 0.12.0; configure `-DTRTMC_EDGELLM_RELEASE=0.12.1` to select the
patch release. The C++ runtime rejects Edge bundles from another release.

```bash
trtmc hunyuan build tencent/Hy-MT2-1.8B --precision fp16 --max-sequence-length 1024 \
  --edge-builder-python /path/to/edge-env/bin/python -o translation.bundle
```

The builder must match the installed SDK and TensorRT. An Edge preparation
failure warns and retries the same native request; successful runtime loads do
not retry generation on a different backend. The existing generic build API remains available.

On Linux x86-64 SM80 with Edge 0.12.1, all three original checkpoints below
passed the two family translation cases at FP16, batch 1, TP1 and capacity
1024. All six Edge outputs matched the independent HF FP32 reference text
and token IDs. The 0.12.0 runtime correctly rejected a 0.12.1 bundle. These
checks do not establish support for packed weights or other targets.

On SM80 with 0.12.0, the original HY-MT1.5-7B, Hy-MT2-1.8B, and Hy-MT2-7B
checkpoints each passed both owning translation cases through Edge and through
warned native TensorRT fallback. All twelve outputs matched the independent
FP32/eager reference text and generated IDs. These results cover FP16 compute,
TP1/batch 1, capacity 1024 and the two greedy translations per manifest, not
other capacities, sampling policies, quantizations or GPU architectures.

## Earlier 0.11 integration

The results below are for 0.11; they are not 0.12 qualification.


This family owns dense Hunyuan metadata, graph/weight semantics, tokenizer,
runtime and validation. It imports no other model family.

The Edge route supports original dense FP16, TP1/batch1 on the exercised Linux
x86-64 SM80 platform. Other requests use the native TensorRT graph. The native
graph applies Q/K RMSNorm **after** RoPE and uses Hunyuan's fixed
DynamicNTKAlpha base; it does not substitute ordinary Llama semantics.
Build failure warns and retries native with the unchanged request. Cancellation
and publication errors do not retry. Inference errors propagate.

Enable the pinned 0.11 CMake SDK and set its install prefix in CMAKE_PREFIX_PATH.
An ABI-compatible installed tensorrt-edgellm==0.11.0 Python package is used
when available, otherwise the provisioned SDK's private Python is used.
The wheel alone does not replace the required C++ SDK development payload.
No installation or download occurs during adapter dependency discovery.

Build with the existing command:

    trtmc build /path/to/Hy-MT2-7B --precision fp16 --max-sequence-length 1024 -o model.bundle
    trtmc run model.bundle --use-chat-template true --temperature 0 --prompt '...'

Edge runtime controls that have no mapped upstream equivalent are rejected.
The current raw tokenizer contract inserts no BOS/EOS; the chat template owns
the start-of-text and user terminator. Capacity is checked before generation.

Hy-MT2-1.8B uses a family-owned pretokenizer for its exact three-Split tokenizer
contract. It preserves the original vocabulary, merges, added tokens and chat
template, and passes token IDs through Edge's public pretokenized-input API.
The fixed patterns use linear Unicode-codepoint scans; unknown tokenizer
contracts fail closed. Vocabulary-derived filtering preserves the checkpoint's
unknown-base-symbol policy. Edge still performs BPE merges, generation, sampling, EOS and output
decoding. Single-Split sibling checkpoints retain the original Edge path.
This avoids a reproduced Edge 0.11 byte-offset/codepoint-indexing failure
without modifying the checkpoint or upstream source. Direct upstream CLI
tokenization remains affected; adapter success is not an upstream fix.
The SDK installation includes the Edge plugin beside the family runtime DSO.

## Validation scope

The owning manifests compare deterministic translations to an independent
Hugging Face FP32/eager model with the existing 0.15 normalized-edit-distance
gate and explicit semantic answers. The project remains pinned to Transformers
5.2. Hunyuan's independent HF oracle
requires >=5.6,<6. The family declares the official Transformers 5.14.1 source
in tests/reference-source.json using the existing reference-source convention.
Provide that checkout through TRTMC_REFERENCE_SOURCE_DIR: an isolated child
uses its src/ directory with the existing test dependencies, while Model
Connect keeps the installed Transformers 5.2. No shared dependency is upgraded.
Alternatively set TRTMC_HUNYUAN_REFERENCE_PYTHON to an explicitly provisioned
reference interpreter; the tested oracle uses Transformers 5.14.1 and Torch 2.13.
Neither path installs or downloads packages during testing. The evidence records
the actual reference version and import path. Missing source/dependencies fail
rather than skip. CI must provision the declared reference checkout.
The isolated child defaults CPU thread pools to one thread, honors explicit
caller settings, and leaves the parent process environment unchanged.

Local-source Model Connect validation covers HY-MT1.5-7B, Hy-MT2-1.8B and
Hy-MT2-7B with the pinned manifests: original weights to FP16, SM80, TP1/batch1,
input/KV1024, greedy weather and idiom translations. Both texts and generated
token IDs match the independent FP32 oracle. For the 7B checkpoints, initial
reference-only host thread failures were recovered against the exact saved
runtime outputs with the unchanged oracle and assertions; the original failed
pytest records remain failures. These results do not qualify other precision,
full context, sampling, hardware or full-checkpoint native fallback. They also
do not establish installed-package or remote CI qualification.

Tokenizer validation separately covers original prompts, all added tokens,
Unicode and BPE boundary cases, and near-limit inputs. It does not replace
the owning model quality checks. Upstream smoke passes alone are never Model
Connect quality qualification.

## Native fallback validation

Hy-MT2-1.8B (SM80), Hy-MT2-7B and Hy-MT1.5-7B (SM86) each pass both
owning translations through the native TensorRT builder and Model Connect
C++ runtime with the Edge SDK absent: FP16, TP1/batch1, context1024,
TensorRT 11.1 in the recorded local environment. These retained results do not
qualify the repository-pinned TensorRT environment; that requires fresh
current-head CI. All six requests match the independent FP32 reference token
IDs and text exactly; the existing 0.15 normalized edit-distance and semantic
gates are unchanged. These results do not qualify other capacities, sampling
policies, precisions or platforms.

The former decode compiler assertion was reduced to a single masked
IAttention layer. The family now expresses explicit-mask attention with native
TensorRT mathematical primitives. Projection and attention reductions use
FP32 accumulation, with requested low-precision outputs and cache storage;
normalization, scalar scaling and SiLU preserve the family's rounding order.
TensorRT still owns lowering and tactics. There is no GPU- or version-specific
native graph branch and no ONNX conversion.

The native tokenizer also owns the exact Hy-MT2 three-Split sequence, using
ICU Unicode categories and the checkpoint's unchanged BPE vocabulary/merges.
Unknown base symbols are omitted before merging, matching the checkpoint
policy. The existing tokenizer/request contract test runs without the Edge SDK.
The Edge adapter remains separate and unchanged.

The original tiny FP32 math test passes unchanged. An additional private
matching-precision FP16 diagnostic has small per-logit differences and remains
a recorded numerical investigation, not a new CI gate. Full-model translation
parity is not claimed as proof of general logit equivalence.
