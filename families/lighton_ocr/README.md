# LightOnOCR

`lighton_ocr` owns `lightonai/LightOnOCR-2-1B`, including the checkpoint's
legacy `mistral3` metadata and `LightOnOCRForConditionalGeneration`
architecture. The pinned checkpoint revision is
`be7c41313c30e940fe5571de59e5fabc779e00c8`.

The initial path is image-only OCR through `images_text_to_text`: one user
message, one RGB image, and empty text. It builds the complete 24-layer Pixtral
encoder, spatial merger and projector, and the complete 28-layer Qwen3 decoder
with tied embeddings. The default build runs both engines in BF16, the
checkpoint's own type, with every RMS normalization in FP32; `--precision fp32`
expands the original BF16 values to FP32 throughout. Both engines read and
write FP32 tensors, so the runtime and bundle format do not depend on the
precision. TensorRT owns GPU lowering and tactic selection. Native inference uses
the family DSO and the public Task/backend contracts without Python inference.

## Build

Prepare a matching native development environment using the repository's
[source-build instructions](../../website/docs/getting-started/source-build.md).
Install this family's optional dependencies in the selected build/reference
environment:

```bash
python -m pip install -r families/lighton_ocr/requirements.txt
```

From the checkout root:

```bash
PYTHONPATH=core/builder:. python -m tensorrt_model_connect build \
  lightonai/LightOnOCR-2-1B \
  --revision be7c41313c30e940fe5571de59e5fabc779e00c8 \
  --max-sequence-length 4096 \
  --output /tmp/lightonocr-2-1b-bf16.bundle

cmake --build "$BUILD" --parallel --target \
  trtmc trtmc_backend_trt trtmc_model_lighton_ocr
```

The default sequence capacity is 4,096 tokens, shared by the expanded image
prompt and output. The bundle stores `vision.plan`, `decoder.plan`, the FP32
embedding table, tokenizer assets, and family-owned runtime metadata.
The decoder maintains compact key/value caches during greedy generation.
The default output budget, including EOS, is capped at 1,024 tokens and the
bundle's sequence capacity. The runtime checks that each image prompt and
requested output budget fit the bundle capacity.

## Native OCR

The CLI passes one image and an explicitly empty text part to the public
`trtmc::ImagesTextToText` Task:

```bash
"$BUILD/trtmc" run /tmp/lightonocr-2-1b-bf16.bundle \
  --runtime-root "$BUILD" --image document.png --prompt '' \
  --max-new-tokens 1024
```

Only deterministic greedy generation (`temperature=0`) is accepted. Each
request starts with fresh decoder cache state. Multiple images, nonempty text,
tools, other message roles, and conversation history are rejected.

The official reference is Transformers 5.2.0
`LightOnOcrForConditionalGeneration` and `LightOnOcrProcessor`, explicitly
loaded with `use_fast=False`. This selects the Pillow-based
`PixtralImageProcessor`, even though the original metadata names a fast
processor. Native preprocessing implements that selected RGB bicubic byte
resize, patch-aligned dimensions, rescaling, normalization, and axial image
positions. The checkpoint maximum image edge is 1,540 pixels; patches are
14 × 14 with a spatial merge factor of two. Odd patch grids use the
checkpoint's floor-crop merge behavior.

## Precision

`bf16` (default) and `fp32` are accepted; `fp16` is refused because the Pixtral
encoder overflows FP16 on real document pages (non-finite image features on 15
of 16 OCRBench pages). Measured with TensorRT 11.5 against Transformers 5.2.0
FP32 (eager attention) on 16 OCRBench document pages (8,561 teacher-forced
output tokens) and 299 OCRBench text-recognition crops:

| Build | Teacher-forced top-1 | Logit rel. L2 | Pages with identical output | Mean page CER | Crop accuracy |
|---|---|---|---|---|---|
| Transformers BF16 | 99.75% | 0.0138 | 11 / 16 | 0.114 | - |
| `fp32` | 100% | 0.000002 | 16 / 16 | 0 | 71.6% (= Transformers FP32) |
| `bf16` B200 | 99.71% | 0.0124 | 8 / 16 | 0.114 | 70.9% |
| `bf16` B300 | 99.82% | 0.0129 | 12 / 16 | 0.089 | 70.6% |

Greedy OCR of a long page diverges once one token flips, so whole-page CER
follows Transformers BF16 rather than FP32. No build produced a non-finite
value.

Engine time for one page (vision encoder, prefill and greedy decode with the
key/value cache kept on the GPU) and plan size, TensorRT 11.5:

| Page (prompt / output tokens) | B200 `fp32` / `bf16` | Speedup | B300 `fp32` / `bf16` | Speedup |
|---|---|---|---|---|
| 507 / 1,024 | 8,215 / 4,480 ms | 1.83x | 7,577 / 4,203 ms | 1.80x |
| 2,487 / 458 | 7,314 / 3,813 ms | 1.92x | 6,727 / 3,535 ms | 1.90x |
| Plans (vision + decoder) | 3,861 / 1,944 MiB | | 3,861 / 1,942 MiB | |

The native runtime currently copies the whole FP32 decoder key/value cache
between host and device at every generated token. That copy, not the engines,
sets the native `trtmc run` request time, so it changes little with the
precision:

| Input (output tokens) | B200 `fp32` / `bf16` | Speedup | B300 `fp32` / `bf16` | Speedup |
|---|---|---|---|---|
| Text crop (3) | 63 / 44 ms | 1.44x | 86 / 68 ms | 1.25x |
| Test invoice (141) | 9.99 / 10.84 s | 0.92x | 15.5 / 14.6 s | 1.06x |
| Page, 507-token prompt (1,024) | 184 / 178 s | 1.04x | 261 / 216 s (`bf16` stops at 915 tokens) | 1.08x per token |

Keeping the cache on the device is a separate runtime change.

## Validation

The [FP32 manifest](tests/manifests/lightonocr-2-1b-fp32.json) declares a
672 × 448 synthetic invoice, the original image-only prompt, FP32 eager
attention with caching, and a 1,024-token greedy budget. Its
[fixed thresholds](tests/thresholds/lightonocr-2-1b-fp32-invoice.json) require
native/reference preprocessing and image-feature parity, two complete
teacher-forced vocabulary-logit comparisons, and exact nonempty generated
text/token IDs ending in EOS. The [BF16 manifest](tests/manifests/lightonocr-2-1b-bf16.json)
runs the same case against the same FP32 reference with
[bounded thresholds](tests/thresholds/lightonocr-2-1b-bf16-invoice.json): image
features and logits within BF16 bounds, the same argmax for both teacher-forced
steps, and a generated text within a character error rate bound that also
contains the expected fragments. The independent reference imports no family
graph implementation.

The reference uses the active test interpreter by default, matching CI's pinned
Transformers 5.2.0 and compatible PyTorch/torchvision environment. When build
and reference dependencies differ, set the optional
`TRTMC_LIGHTON_OCR_REFERENCE_PYTHON` to the separate reference interpreter.
The reference still verifies its exact Transformers version and FP32 settings.
Run the declared checkpoint E2E with the matching native targets and a fresh
artifact directory:

```bash
PYTHONPATH=core/builder:apps/benchmark:. \
TRTMC_LIGHTON_OCR_MODEL_DIR=/absolute/pinned-checkpoint \
TRTMC_BINARY="$BUILD/trtmc" \
TRTMC_RUNTIME_ROOT="$BUILD" \
TRTMC_NATIVE_BUILD_DIR="$BUILD" \
TRTMC_E2E_ARTIFACT_DIR=/absolute/new-evidence-directory \
python -m pytest families/lighton_ocr/tests --e2e-model lighton_ocr -q

PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/lighton_ocr/tests -m 'not gpu and not trt and not e2e' -q
PYTHONPATH=core/builder:apps/benchmark:. python -m tools.model_ci validate
git diff --check
```

Qualification applies to the executed checkpoint, fixture, BF16 and FP32
profiles, single GPU, batch one, TP1/CP1, and declared token capacity. Other
documents and languages, larger contexts, quantization, batching, distributed
execution, streaming, and corpus-level OCR accuracy require their own evidence.
PDF rendering is outside the native Task; provide an RGB page image.
