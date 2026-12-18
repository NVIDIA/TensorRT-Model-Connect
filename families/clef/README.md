# Clef structured decisions

This family implements the released Clef and Clef-Flash checkpoints:

| Checkpoint | Revision |
| --- | --- |
| [Cloudflare/clef](https://huggingface.co/Cloudflare/clef) | `2f3de3dd85f379784083b0814d997ab627200f0c` |
| [Cloudflare/clef-flash](https://huggingface.co/Cloudflare/clef-flash) | `fde727a287004204b7518dcc983fe64379776712` |

Each bundle uses its checkpoint's complete backbone, vision encoder, output
embeddings, and joint schema head. The family evaluates
the complete schema in one forward pass and returns per-option probabilities;
there is no autoregressive answer generation.

The reference is the release's `joint_schema_model.py` with Transformers 5.10.2
and BF16 weights. The production runtime is C++ and executes native TensorRT
graphs through ModelConnect. Python and Torch are used for building and
reference validation, not inference.

The public Task accepts a JSON document up to 4 MiB with at most 64 nested
objects and arrays, including the root. The model’s token budget still applies.

## Task SDK

New bundles default to `decision_record_to_scored_answers` for records with
text or JSON state. If a bundle contains `vision.plan`, it also exposes
`visual_decision_record_to_scored_answers` for decoded RGB images and ordered
video frames. Supply timing and sampling settings in `media_kwargs` using
the same format as the original records. UInt8 input uses byte intensities;
finite normalized Float32 values are rounded to the nearest byte.

Both C11 and C++17 return the family’s answer document, input token count and
ordered per-question option IDs, logits and probabilities. The
`trtmc clef decide` command continues to resolve record-relative media paths
and prints the answer document. Existing `structured_decision` bundles
expose the new Tasks when opened with the updated runtime.

## Build and run

Start with the repository's [source-build environment](../../website/docs/getting-started/source-build.md).
Build the native CLI, TensorRT backend, and Clef runtime:

```bash
cmake --build build --parallel 8 --target \
  trtmc trtmc_backend_trt trtmc_model_clef trtmc_cli_clef

build/trtmc clef build Cloudflare/clef \
  --revision 2f3de3dd85f379784083b0814d997ab627200f0c \
  --max-sequence-length 512 -o clef.bundle

build/trtmc clef decide clef.bundle \
  --runtime-root build --record families/clef/tests/fixtures/invoice.json

build/trtmc clef decide clef.bundle \
  --runtime-root build --record families/clef/tests/fixtures/outage.json

build/trtmc clef build Cloudflare/clef-flash \
  --revision fde727a287004204b7518dcc983fe64379776712 \
  --max-sequence-length 512 -o clef-flash.bundle

build/trtmc clef decide clef-flash.bundle \
  --runtime-root build --record families/clef/tests/fixtures/clef-flash-outage.json
```

The fixtures reproduce the two complete text examples on the model card. The
invoice record produces `overdue`; the outage record selects `technical`.
The response contains `model`, `answers`, and `usage`, including zero generated
output tokens. The direct-record form can omit `model`; its response uses
`"clef"`. A supplied model string is returned unchanged.

The builder uses BF16, one GPU, and an explicit input capacity. The example
above uses 512 tokens. `--max-questions` and `--max-options` control schema
capacity. As in the reference encoder, the complete schema is retained and the
state is truncated to the remaining capacity. An oversized schema is rejected.
`--max-state-tokens` can impose an additional state limit at inference time.

## FP8 build

`--quantization fp8` quantizes the BF16 backbone projections to FP8 at build
time: DeltaNet `in_proj_qkv`, `in_proj_z` and `out_proj`, full-attention `q_proj`,
`k_proj`, `v_proj` and `o_proj`, and every MLP projection. FP8 weights are not
stored; the static activation scales of both pinned checkpoints are in
`fp8_activation_scales.json` (calibrated with `calibrate_fp8_scales.py`). The
embeddings, norms, DeltaNet `in_proj_a`/`in_proj_b`, `conv1d` and recurrence,
attention, vision encoder and joint schema head stay BF16, as does the last
layer's `down_proj` (an activation outlier). Another checkpoint raises until it
is calibrated. Measured with TensorRT 11.4 at batch 1, the backbone is 1.09x to
1.17x (Clef-Flash) and 1.18x to 1.25x (Clef) faster from 256 to 8,192 tokens,
the bundle is 36% and 44% smaller, and 797 and 801 of 807 held-out decisions
select the same option as the BF16 reference (806 for the BF16 engine). FP8
probabilities differ from the reference by up to 0.077, more than the BF16 E2E
gate allows, so the E2E cases cover only BF16 bundles.

### NVFP4

NVFP4 was not tried (#2010). Clef has no decode step: a request is one
full-sequence forward at batch 1, so the run is not bound by weight reads.

| Item (Clef-Flash, B200, TensorRT 11.4, 256 tokens) | Value |
|---|---|
| BF16 backbone | 15.61 ms |
| FP8 backbone | 13.85 ms (1.13x), 1.8 ms saved |
| Weight bytes removed by FP8 | about 7 GB, about 1 ms to read at 7 TB/s |
| Upper bound for NVFP4 over FP8 | about 0.5 ms (3%) |
| FP8 vs BF16, all inputs (256 to 8,192 tokens, B200 and B300) | 1.09x to 1.17x (Clef-Flash), 1.18x to 1.25x (Clef) |

The DeltaNet recurrence, attention and element-wise kernels keep the rest of
the time. At 8,192 tokens the GEMMs are compute bound and FP4 GEMMs could help
more, but in the dense and hybrid families where NVFP4 was measured its KL
divergence was 3x to 9x that of FP8, and the joint schema head turns small
hidden-state errors into option-probability changes, which are already up to
0.077 with FP8. Worth a measurement only if long inputs (several thousand
tokens) are the main use.

## Images and video

The CLI accepts image filenames in `images` and ordered arrays of frame
filenames in `videos`. Paths are relative to the record file. For example:

```json
{
  "state": {"task": "Review the attached receipt."},
  "images": ["receipt.jpg"],
  "questions": {
    "legible": {"type": "noul", "instructions": "Is the receipt total legible?"}
  }
}
```

The card does not distribute `receipt.jpg`. `tests/media_fixtures.py` creates
a deterministic receipt and video for paired native/reference checks; those
assets are test inputs, not upstream images. Native preprocessing preserves
frame sampling, patch ordering, timestamps, and multimodal position IDs.

For direct C++ integration, load the bundle with `trtmc::load_task`, obtain
`trtmc::IStructuredDecision`, and call `decide(StructuredDecisionRequest)`.
The request holds the JSON record and optional RGB image/video arrays with
pixel values in `[0,255]`. The result includes the formatted response and
per-question option IDs, logits, and probabilities. Calls may use different
records and media while reusing the loaded model.

## Validation and measurement

Enable `TRTMC_BUILD_TESTS` to build the family probes. The family target depends
on them in test builds, including the CI build path.

```bash
TRTMC_E2E=1 TRTMC_RUNTIME_ROOT="$PWD/build" \
TRTMC_NATIVE_BUILD_DIR="$PWD/build" \
TRTMC_CLEF_CHECKPOINT=/path/to/pinned/clef \
TRTMC_CLEF_BUNDLE="$PWD/clef.bundle" \
PYTHONPATH=core/builder:apps/benchmark:. \
python -m pytest families/clef/tests/test_e2e.py --e2e-model clef -q
```

The E2E gate compares every option logit and probability against the original
implementation, requires matching selected options and repeated outputs, and
checks that the native process does not load Python, Torch, or c10. Separate
tests compare token IDs, spans, media patches, and recurrent attention.

Select `--e2e-model clef-flash` for Flash only. Local Flash artifacts can be
provided through `TRTMC_CLEF_FLASH_CHECKPOINT` and `TRTMC_CLEF_FLASH_BUNDLE`.
`--e2e-model clef` selects both checkpoints in this family.

The standard benchmark operation is `decide`:

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m trtmc_benchmark.cli run \
  --manifest-root families --model clef --case clef-invoice \
  --bundle clef.bundle --no-build --runtime-root build \
  --worker build/trtmc_benchmark_worker --warmup 5 --iterations 30 \
  --output clef-benchmark
```

The measurement boundary is the complete public Task call, including record
encoding and response construction. Model loading, compilation, warmup, and
image-file decoding are excluded. `tests/benchmark_compile.py` measures the
same boundary with `torch.compile(mode="max-autotune")` and checks compiled
accuracy before timing.
Pass `--model clef-flash` to select Flash's pinned checkpoint metadata and fixtures.
For fixed-workload comparisons, `--dynamic static` avoids recompiling symbolic
sequence shapes. `--emulate-precision-casts` preserves the original BF16
rounding boundaries. If compiler lowering fails accuracy, `--aten-layer-norm`
retains the original normalization kernel. Each receipt records these settings
and any ATen fallbacks; failed accuracy runs do not produce timing results.
The comparison tools report the selected manifest separately from supplied
local artifact paths. They do not authenticate local checkpoint or bundle
contents against the Hub revision; a passing comparison alone is not proof
of that identity.

To check changing text and media requests through one loaded Task, run:

```bash
PYTHONPATH=core/builder:apps/benchmark:. \
python -m families.clef.tests.compare_sequence \
  --checkpoint /path/to/pinned/checkpoint --model clef-flash \
  --bundle clef-flash.bundle --runtime-root build \
  --probe build/clef_task_probe --output clef-flash-sequence
```

This checks every manifest case twice, with the same per-option accuracy gates
as E2E, and requires exact repeatability after the intervening requests.

The following historical measurements describe the 27B qualification in
[PR #1598](https://github.com/NVIDIA/TensorRT-Model-Connect/pull/1598).
On GB300 with TensorRT 11.1.0.106, all seven E2E cases passed against the pinned
original implementation. This includes the two model-card text examples,
alternative answers, multilingual input, a receipt image, and video frames.
The largest absolute option-probability difference is 0.002188. The BF16 gate
now uses `atol=0.015, rtol=0.01` for probabilities, because the BF16 reference
is itself up to 0.006 from its FP32 forward (0.016 on the video cases), and
`atol=0.125, rtol=0.015` for logits. A 16,384-token request also passes those
gates. Reusing one native Task across text, image, video, and maximum-length
requests preserves repeatability.

Measured warm median Task latency is 41.5 ms for invoice, 42.3 ms for outage,
42.7 ms for receipt, and 45.4 ms for video (five warmups and 30 samples each).
The compiled text reference takes 55.4 ms and 64.4 ms respectively. Both use
the full request boundary described above. These numbers exclude the native
bundle's approximately 186-second load time.

The Torch 2.12.0+cu130 media baseline initially fails in an Inductor
masked-scatter scan kernel on this setup. `benchmark_compile.py` provides the
explicit `--aten-masked-scatter` option to compile the remaining model while
retaining the original ATen operation; each receipt records this fallback.
It also regenerates graph IR because cached graphs do not reflect a changed
decomposition table. Keep compiler failures separate from completed timing
samples when comparing the implementations.

Stricter intermediate vision-feature and synthetic layer diagnostics still
have numerical mismatches. Their thresholds have not been relaxed. These
component results remain distinct from the passing end-to-end output gates;
this is not a general hardware or release-readiness claim.
