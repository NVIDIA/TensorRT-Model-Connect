---
title: Benchmarking Reference
---

# Benchmarking reference

The benchmark application sits above TRTMC's public build and task APIs. It
does not register model families or import family implementation code.

## Single-model benchmark

Pose refinement and crop tracking accept preprocessed rendered and observed
crop batches. By default each batch includes `query_poses_path` and must match
the model's actual candidate matrices exactly. When the input corpus defines
fixed tensors that are independent of the pose, set `pose_independent: true`
on that batch and omit the pose file. Both modes check the stage, iteration,
hypothesis count and crop storage. Each observation records the actual callback
poses.

Use `--data` to supply a JSON or JSONL file of Task requests. Each record
provides the inputs to one request. Place files expanded into that request,
such as a prompt file, decision document, recorded observation or noise file,
in the data file's directory or a subdirectory. Relative paths for these
inputs start at the data file's directory. An external `prompt_repeat` can
expand to at most 16 MiB of UTF-8 text. Supply one prompt for a single video
and a positive integer for the number of repeated frames. To send an ordered
clip, list the frames in `frame_paths`. A supplied count must match the list
length. Media paths in a data file are relative to that file. Put public
request fields directly in `request`. An external record takes precedence
over a conflicting request override or sweep.

Install TRTMC, then select an installed runtime root containing the core
runtime, TensorRT backend, and required family DSOs:

```bash
trtmc-bench list models
trtmc-bench run \
  --model distilgpt2 \
  --runtime-root /opt/trtmc/lib \
  -o results/distilgpt2
```

`trtmc-bench` reads family-owned manifests under
`families/*/tests/manifests/`. Missing bundles are built through the public
builder and cached; pass `--no-build` when every selected bundle must already
exist.

A family manifest may list alternate primary Task IDs in `compatible_bundle_tasks`.
Each ID must be an allowed choice in that family's build Task selector. For a
bundle passed with `--bundle`, the benchmark can reuse one of those older
headers when the family, checkpoint ID and revision, and recorded build
settings match, including precision, quantization and parallel layout. It
checks the stored primary and calls the requested public Task at runtime.

The benchmark checks bundle identity with `trtmc inspect`. An alternate
primary requires the recorded checkpoint to match the manifest's pinned
`hf_id` and `hf_revision`. For the expected primary, the benchmark compares
[build provenance](../architecture/bundle-format.md#build-provenance) with the
manifest pin when both identify a checkpoint. A build from an explicit
`--model-dir` uses the caller's checkpoint and skips that pin comparison. Each bundle-preparation record in
`result.json` keeps the recorded provenance, and the report shows it with the
case's reproduction details. The cache receipt next to a managed bundle only
decides whether the bundle is rebuilt.

Run a checked-in multi-model specification with:

```bash
trtmc-bench run apps/benchmark/example.yaml -o results/example
```

Use `trtmc-bench --help` and subcommand help as the authoritative option list
for the installed version.

## Timing boundary

Candidate timing measures the public family task call. Bundle construction,
process startup, task loading, warmup, telemetry, and report generation are
outside that measurement. Asset loading is also excluded unless a case
explicitly includes it.

Each observation also reports `engine_gpu_ms`: the GPU execution time of the
TensorRT engine launches made by that call. The TensorRT backend records a CUDA
event pair on the engine stream around each enqueue or CUDA graph launch, and
the worker sums them per call (`engine_launches`, and per module timing label in
`engine_gpu_ms_by_label`). Host work in the call, such as tokenization, input
preparation, copies outside the launch, sampling, and synchronization, is not
part of it, and neither is GPU work outside TensorRT engines. `result.json`
summarizes it as `metrics.engine_gpu_ms` with the per-pass values in
`engine_gpu_samples_ms`; it is absent when the call launches no TensorRT engine.
The wall-clock `runtime_e2e_wall_ms` stays the primary metric.

The native worker stops the clock before formatting an observation or
destroying the previous iteration's result. New receipts explicitly include
`observation_serialization_included: false`. Earlier worker revisions included
observation formatting in the measured duration; account for that boundary
change when comparing historical measurements. No comparison threshold changes
with this correction.

Generated media is retained automatically for semantic tasks. Each measured
audio output is an interleaved FLOAT32 WAV; images and ordered video frames use
the existing CLI PNG encoding. Consumed conditioning images are also retained.
The JSON observations reference these files relative to the case directory, so
keep that directory with its report when moving or archiving results. Warmup
does not write media, and the summary references the final measured result.
Legal empty audio is explicitly marked empty, without a fabricated waveform.

Speech-dialogue observations retain the consumed input as a FLOAT32 WAV and
separate WAVs for audio events. `event_audio_artifacts` follows the unchanged
`events` array: null entries have no audio file. The HTML shows input audio,
effective system prompt, text/tool events and per-event players with epoch and
sequence numbers. It does not splice events or epochs into a fabricated timeline.

WAV and PNG serialization is outside the call timer. Streaming TTS must copy
borrowed callback samples while they are valid; that copy is inside the public
call and is declared by `streaming_pcm_copy_included: true`. Account for this
receiving cost when comparing a streaming reference. PNGs are visual previews,
not a substitute for the family's original floating-point correctness checks.
Dialogue input buffers remain alive through observation so the retained input
is the decoded data actually supplied, not a later reread of the source file.
Their release, like result release, is outside the measured call; the existing
asset-loading option still controls whether file decoding is timed.
For older dialogue workers with timed asset loading, decoded-input release was
inside the timer; account for this boundary change in historical comparisons.

The HTML report displays recorded text, playable audio, and image/frame previews
next to the input prompt. Image editing also shows the images actually supplied
to the task. Video frames retain their recorded order and timestamps; no frame
rate is inferred when a timeline is absent. Missing or unsafe media references
are shown as unavailable rather than embedded from outside the case directory.

## Release qualification against native models

Repository-only Accuracy and Performance qualification of every ready catalog
model against its native Hugging Face / PyTorch model is run with the
AIPerf-based harness in `apps/aiperf_qual` (`trtmc-aiperf-qual`). It is
separate from the installed `trtmc-bench` user interface above and is not
included in the wheel. See `apps/aiperf_qual/README.md` for the machine
environment, the Task defaults, and the reports.

## Adding coverage

- Add a weight or profile to the owning family's test manifest catalog.
- Qualification derives from the catalog entry and its Task; put a profile's
  AIPerf exceptions and benchmark definitions in
  `apps/aiperf_qual/config/models/<profile>.yaml`, and a profile no run can
  qualify in `apps/aiperf_qual/config/exclusions.yaml`.
- Add benchmark code only when a genuinely new public task interface needs a
  task adapter.

Retain raw observations and reports together with the commit, model revision,
runtime root, target GPU, TensorRT version, warmup count, and iteration count.
Correctness validation should precede performance comparison.

## Semantic Task SDK integration

Migrated bundles select the C Task SDK before execution; non-migrated bundles
retain their existing path. A failed C call is never retried through an old
interface. The worker currently has semantic routes for prompt continuation,
conditional generation, corrupted-text reconstruction, summarization,
image/text generation, point, quantile or joint forecasting, and the following
media, perception and feature workloads. An SDK Task not listed here needs its
own explicit benchmark inputs; a shared operation name does not imply support.

| Operation | Semantic Tasks |
| --- | --- |
| `generate_audio` | `TextToAudio`, `TextToSpeech`, `StreamingTextToSpeech` |
| `transcribe` | `SpeechTranscription`, `SpeechTranslation`, `StreamingSpeechTranscription` |
| `speak` | `SpeechToSpeechResponse` |
| `generate_image` | `TextToImage`, `ImagesTextToImageEdit`, `BatchTextToImage`, `TextToVideo`, `ImageTextActionToVideo` |
| `classify` | `ImageToClassScores` |
| `extract_features` | `ImageToTokenFeatures`, `ImageToPooledFeatures`, `ImageToTokenAndPooledFeatures`, `ImageToSpatialFeatures` |
| `segment` | `ImageToSemanticSegmentation`, `ImagePointsToMasks` center helper |
| `segment_prompted` | `ImagePointsToMasks`, `ImageTextToInstanceMasks` |
| `disparity` | `StereoImagesToDisparity` |
| `encode` | `TextToPooledFeatures`, `TextToTokenFeatures` |
| `embed` | `TextToEmbedding` |
| `rerank` | `TextQueryDocumentsToRelevance` |
| `decide` | `IStructuredDecision` |
| `control` | `ImageStateToActionChunk` |

Structured decisions accept an opaque JSON `document` or `document_path`, with
optional `image_paths` and `video_frame_paths`. The family interprets the schema.
Timing covers record encoding, inference, and response construction; media-file
decoding follows the benchmark's asset-loading policy. The output retains each
question's option logits and probabilities.

For semantic Task manifests, explicitly specified generation controls retain
their types; omitted controls use the family defaults. A testcase can supply
additional family-declared keys through its `config` object. Flat and nested
duplicate keys are errors, not an implicit override mechanism. Model data stays
in typed request fields, never in Config. A quantile or channel axis is not a
request batch. Joint forecasts retain both point and quantile outputs from one
family evaluation.

With a rebuilt RWKV `text_continuation` bundle, the worker returns zero tokens
for an explicit `max_new_tokens=0`. The old RWKV `text_generation` runtime used
a 128-token budget for that request. Omit the field to keep that budget.

Audio SDK inputs retain WAV sample rate and interleaved channels. Duration uses
frames divided by sample rate; `num_samples`/`output_samples` remain scalar PCM
counts, with explicit `channels` and `output_frames`. Transcription retains text,
token IDs and the family's actual segment timestamps. The worker's existing
`max_new_tokens` spelling maps to the declared `max_output_tokens` Config key for
one-shot transcription/translation only; streaming ASR keeps `max_new_tokens`.
`language` is the typed ASR source language or TTS language, and translation has
a separate optional `target_language`. Absent languages use family defaults.

Streaming ASR measures a fresh stream for every invocation, including creation,
chunk submission, finalization and release. Its separate `first_partial_ms`
clock begins after stream creation. Packetization defaults to 160 ms and never
splits an interleaved frame. Streaming TTS measures the direct synchronous
callback API, including copies of borrowed PCM. Retained WAV files are written
after that call, outside its timer; no extra worker or inference is added.
An explicit `streaming` input must agree with the semantic Task. Failed or stopped
calls are operational failures, never completed measurements. Native-batch
audio and dialogue-session benchmarks are not included in these routes.

Image batches make one native batch call with ordered prompts and optional
`seeds`/`item_configs` arrays. Their lengths must match the request count, and
shared/item duplicate keys are rejected. Scalar replay uses
`initial_latents_path`; this does not define a broadcast input for a batch.
Video metrics count actual clips and all returned frames, including any
`conditioned_prefix_frames`. Thus `frames_per_s` is returned-frame throughput,
not newly predicted-frame throughput or an inferred playback FPS. Returned
timestamps and the conditioned prefix remain explicit in the output.
A worker-only completion has no produced media and fails this
single-process benchmark instead of counting as an image or video.

Pooled and token features remain different workloads. The joint image feature
Task returns both hidden and pooled arrays from one call. Classification keeps
the original score representation, and document-list reranking preserves order;
the list interface alone is not evidence of native GPU batching. SAM's `segment`
helper uses a center foreground point and thresholds the **first** family-selected
mask at zero; explicit points use `segment_prompted`, which keeps all masks.
Empty masks remain empty. Confidence and predicted IoU are reported separately.

Disparity writes the final F32 map beside the result JSON after measurement,
retaining dimensions and the left-grid `x_left_minus_x_right` convention. File
flush errors fail the run. New semantic image/feature routes honor an explicit
`asset_loading_included=true`; older legacy image/feature paths did not all honor
that flag, so historical comparisons must account for this boundary. Stateless
action chunks preserve schema, values and timing; they do not emulate a queue.

`trtmc_dataset_benchmark` preserves its separate, explicit benchmark workload:
12000 maximum new tokens, temperature/top-p 1, top-k 1, min-p 0, seed -1,
chat formatting off, thinking on, boxed-answer stopping off and check interval
16. These defaults apply only to controls declared by the selected Task; an
explicit unsupported flag fails even when its value equals a default. They are
application workload choices, not shared runtime or QuickStart defaults.
`--set NAME=VALUE` accepts additional declared scalar/list controls on semantic
bundles, using the same text parser as the CLI. Each successful sample records
the exact `submitted_config`; absent, family-computed values are not fabricated.

For RWKV's `text_continuation` Task, the dataset benchmark accepts zero for
both `--max-new-tokens` and `--top-k`. A zero token budget gives empty text
and IDs, zero phase timings and zero `tokens_per_sec`. The `wall_ms` field
still measures the task call. The legacy `text_generation` path requires
both options to be at least 1.

The dataset benchmark stages the JSONL report beside the destination and
atomically replaces it only after every sample succeeds and the file closes.
A failed run leaves any previous report intact. Use a regular file path in
a writable directory. Symlinks and special files are rejected.

Use `--task TASK_ID` to select a bound prompt-only Task, including a secondary
text capability of a multimodal bundle. Without it, the dataset benchmark uses
a prompt-compatible primary Task, or the sole bound prompt-compatible Task.
Multiple candidates require an explicit selection. Unknown, unbound or
incomplete-input Tasks fail; a failed call never retries another Task or the
existing family path. The result's `task` identifies the executed Task and
`bundle_task` retains the bundle's primary identity. Existing bundle modes reject
`--task`, just as they reject `--set`.

Translation passes the prompt as source text, leaving source and target languages
absent so the family can use its declared bundle defaults. A family without an
applicable default rejects the request; the benchmark does not invent a language.
Tasks needing additional inputs, such as images or latent tensors, are not
complete dataset-prompt requests and are not synthesized from the prompt.

For nonnegative base seeds, both dataset paths add `seed_index` when present,
otherwise the sample's zero-based row index. Overflow fails instead of wrapping.
Dataset timing ends before answer extraction and JSON output. Preserve the
bundle, submitted parameters and software revision when comparing these runs.
