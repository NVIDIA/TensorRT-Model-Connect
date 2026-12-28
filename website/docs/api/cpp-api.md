---
title: C and C++ Task SDK
---

The new SDK is experimental until its first stable release is announced.
It applies to families migrated to the internal semantic Task contracts.
Adding a shared contract does not advertise it on an unmigrated model.
Use [Task interfaces](task-interfaces.md) to find family declarations,
public headers and examples for each shared Task ID.

## One binary boundary

Applications use the C ABI directly, or compile the header-only C++17 wrapper.
The C implementation calls an internal abstract Task implemented by the loaded
family. There is no intermediate adapter framework and no public C++ vtable ABI.

```text
application
    | depends on
    v
trtmc.hpp: header-only C++ convenience API
    | depends on
    v
trtmc.h + libtrtmc_c.so.1: public C ABI
    | depends on and invokes
    v
internal abstract Task
    ^ implements and depends on
    |
model family
```

Runtime, backend and family DSOs use release-coupled internal C++ contracts
and must be upgraded together. Applications do not include family headers.

## C++ application

For a model that advertises `TextContinuation`:

```cpp
#include <trtmc/trtmc.hpp>
#include <iostream>

int main() {
    auto model = trtmc::Model::load("model.bundle");
    auto text = model.task<trtmc::TextContinuation>();
    auto result = text.run({"Hello"});
    std::cout << result.text();
}
```

Build using the installed SDK, not internal runtime headers:

```cmake
cmake_minimum_required(VERSION 3.20)
project(my_app LANGUAGES CXX)
find_package(trtmc CONFIG REQUIRED)
add_executable(my_app main.cpp)
target_compile_features(my_app PRIVATE cxx_std_17)
target_link_libraries(my_app PRIVATE trtmc::c)
```

User compilation does not require CUDA or TensorRT development headers. The
deployed runtime still needs its native dependencies and selected family/backend
DSOs. With no explicit runtime root, the loader searches the directory
containing the active `libtrtmc_runtime.so`; `LoadOptions::runtime_root` selects
another directory.

`model.tasks()` lists the loaded model's supported contracts. Use
`model.supports<Task>()` before selecting an optional Task. A family can implement
several Tasks, but only advertises those supported by this particular bundle.
Single request, native batch and streaming are separate execution contracts;
required images, frames, state and actions remain typed operands.

Selecting another Task does not change the bundle's primary Task or rebuild it.
The native CLI uses `--task TASK_ID` for explicit selection. Benchmark testcases
can declare `selected_task` in their family-owned manifest, or use
`trtmc-bench run --task TASK_ID` with the usual model and input options.
Selection stays outside Config and must name an interface bound by the loaded
model; unsupported selections fail without retrying another Task.

## C calling convention

`trtmc_get_api(1, 0, &core)` is the only exported SDK symbol. It returns a
versioned table of ordinary C function pointers. C11 callers then use:

1. `core->model_load(...)` to obtain an opaque model handle.
2. `core->model_get_task_api(model, task_id, 1, 0, ...)` to obtain the exact
   typed Task table. Check its version and `byte_size` before accessing fields.
3. A typed Task method, such as `text->run(...)`, followed by `result_view(...)`.
4. The matching release functions for owned results, sessions, models and errors.

The installed `trtmc/trtmc.h` defines every core operation; group headers define
the complete Task tables and layouts. `trtmc/types.h` defines status codes,
fixed-width integer fields and the seven Config value kinds. Public signatures
use only C data, pointers and opaque handles: no STL containers, exceptions,
references or compiler-sized C enums cross the boundary. `TRTMC_CALL` selects
the platform's native C convention (`__cdecl` on Windows); the current runtime
build and loader target ELF platforms. This is not a serialized wire protocol
or a promise of binary interoperability across different machine architectures.

Always check status, even when the returned error handle is null: an allocation
failure can prevent error-detail allocation. C++ wrappers turn failures into
`trtmc::Error`, retaining the C status, and release handles through RAII.

## Structured ranking

`StructuredRanking` (`structured_ranking`, version 1.0) consumes named contiguous
host tensors with FP32, INT32 or INT64 elements. Each feature supplies its name,
shape and byte span. Core checks storage, unique names and overflow; the family
owns tensor names, axes, valid shapes/values, batching and padding. One `run`
performs one native scoring operation. The returned `StructuredRankingResult`
owns one or more named tensors. Iterate over `result.outputs()` to read each
tensor's name, type, shape, data and byte size. Outputs can have different
shapes. Each FP32 score tensor has its own score kind. Core checks for finite
scores and validates probabilities in [0,1]. INT32 and INT64 outputs preserve
exact values such as indices and layout decisions.

C callers use `trtmc_structured_ranking_api_v1::result_view` to obtain a
`trtmc_structured_ranking_result_view_v1`. Iterate over `outputs[0..output_count)`
even for models with a single score tensor. The result layout changed in place.
Rebuild and deploy the runtime, ranking family plugins and callers together.
The Task version alone cannot distinguish the old and new layouts. If you
serve rankings through Triton, update its Model Connect backend before
deployment. The backend must validate each configured output and build the
response from the matching named tensor in `result_view`.

`configure_cache(bytes, memory_ratio)` and `cache_stats()` expose optional cache
controls/statistics through the same Task table; unsupported families report
`supported=0` and reject configuration. Exactly one cap is positive, or both are
zero for the family default. Accounting, accepted ranges and valid lifecycle
states remain family-owned. Calls serialize with `run` on the same model.
Input views borrow through synchronous execution; nested output views borrow
the result lifetime. See the [DLRMv3 family](https://github.com/NVIDIA/TensorRT-Model-Connect/tree/main/families/hstu)
for a concrete mixed-tensor schema and C/C++ consumers.

## Config and ownership

`text.config_fields()` returns the family-declared fields for that loaded Task.
The caller may pass an owned `trtmc::Config`; the Core Runtime's C entry point
transports typed key/value views without imposing sampling defaults. It checks
names, duplicates and types against the family-declared field table before
execution. The Family Runtime supplies defaults and validates ranges and
combinations. Missing is different from explicit zero, false or empty.
There is no model-global configuration merger or silently ignored option.

An embedding result may have an empty `embedding_space` when a local checkpoint
has no known space identifier. Its vectors, pooling and normalization are still
available; two empty identifiers do not imply cross-model compatibility. Families
must not fabricate identifiers or require a hash just to compute an embedding.

`AudioToAudio` in `trtmc/audio.hpp` converts one complete clip, for example in
an audio reconstruction model. Pass a nonempty, finite, interleaved float PCM
clip with an explicit sample rate and channel count. The result owns the
converted PCM and reports its actual rate and channel count. The loaded family
defines supported formats and any preprocessing. The C table is
`trtmc_audio_to_audio_api_v1` in `trtmc/audio.h`.

`PointsToEmbedding` takes one point cloud as row-major `[num_points, input_dim]`
float32 values and returns the same embedding result. The C++ wrapper rejects a
span that does not hold exactly `num_points * input_dim` floats; the C request
carries no float count, so a C caller must supply that many. The Core rejects a
zero `input_dim`, a `num_points` beyond the uint32 range and a null pointer for
a nonempty cloud. Which columns the model expects (for example XYZ plus color),
which point counts it accepts and any normalization or sampling are the
family's to define and validate.

`TextVideoToTemporalSpan` in `trtmc/video.hpp` takes one clip, a nonempty text
query and the original clip duration in seconds. Optional frame timestamps
use the same clip-relative clock. The value returned by `run` contains
`start_seconds` and `end_seconds`, both within the supplied duration. Core
checks their order and range. The C table is declared in `trtmc/video.h`.

`TextToMesh` in `trtmc/mesh.hpp` takes a text prompt and returns an owned
triangle mesh. Its view exposes XYZ float32 triplets, zero-based vertex indices
in triples and optional linear RGB float32 triplets in `[0,1]`. The result owns these
arrays until it is released, even after the model is released. The loaded
family defines the mesh coordinate frame and units. The C table is declared in
`trtmc/mesh.h`.

`SeriesToRegressionValues` consumes one `SeriesHistory` and returns finite
predictions indexed by target, with optional target names and units. It has no
forecast horizon or probability-distribution parameters. It uses the existing
`forecast --input` CLI and `regress` benchmark operation; independent-series
batching is not implied by the scalar Task.

`SpatialFeaturesToClassScores` in `trtmc/features.hpp` accepts named host FP32
CHW feature maps and returns an owned class-major score grid with ordered class
names and an explicit score kind. The loaded family defines input names, feature
dimensions and coordinate meaning. Independent class probabilities may overlap;
Core does not normalize them or reduce them to one label per cell. The C table
is declared in `trtmc/features.h`.

`TextRegionFeaturesToPretrainingScores` in `trtmc/features.hpp` accepts one
tokenized text sequence and a matrix of caller-supplied visual region features.
It returns raw vocabulary logits in text-then-region order and explicit labeled
relation logits. The C table and borrowed-input lifetimes are documented in
`trtmc/features.h`.

Family Runtime returns `IModel::task_bindings()` records built with
`bind<SharedTaskInterface>(*this, fields)`. Core Runtime retains the correctly
adjusted interface address and immutable metadata snapshot, rather than testing
each Task with repeated RTTI casts. This does not change the release-coupled
internal C++ boundary or expose a public C++ vtable.

| Object | Lifetime |
| --- | --- |
| Synchronous inputs and Config views | Borrowed until that call returns. |
| C model metadata | Borrowed until model release; C++ metadata queries copy it. |
| Result views | Borrowed from their owned result; release the result after reading. |
| Stream/session | Retains the model and its DSO; family copies retained inputs before returning from creation. |
| Device mask view | Producer-complete at return; invalidated by the next segment attempt or session release, as its typed contract states. |
| Crop-provider buffers | Kept by the callback lease while consumed; not retained beyond the enclosing pose call. |

Stateful contracts define their own `next`, `append`, `finish`, `cancel`, reset
or clone operations. Do not replace their lifecycle with a generic `run` loop.
A live session excludes conflicting execution on its model with `TRTMC_BUSY`;
this does not add a shared scheduler or promise multi-tenant execution.
An `ImageStateActionQueue` permits a serial `ImageStateToActionChunk` call on the
same model without consuming or replacing its buffered actions. Overlapping or
reentrant action calls still return `TRTMC_BUSY`; other session exclusions remain.
`ImagesStateTextToActionChunk` follows the same rule as `ImageStateToActionChunk`.
It takes named camera images, one state vector and a UTF-8 instruction: camera
names are keys the loaded family defines, their order carries no meaning, and the
Core checks only that names are present, unique and paired with valid images.
Which cameras, state size and text the model requires is the family's to validate.
Session release must not race another call.

## Pretokenized document layout

A model that advertises `document_tokens_to_token_and_pooled_features` v1.0
accepts token IDs and one normalized page rectangle per token. The box matrix
has four columns ordered left, top, right, bottom, with all coordinates in
[0, 1]. Optional attention masks and token-type IDs have the same length as the
token array. The mask uses 0 and 1. The model family owns vocabulary limits,
token-type semantics, and any default for omitted arrays.

C11 callers obtain a `trtmc_document_tokens_to_token_and_pooled_features_api_v1`
table. C++17 callers use `model.task<trtmc::DocumentTokensToTokenAndPooledFeatures>()`.
The result owns one token-feature row per supplied token, including masked
tokens, and a separate pooled vector. Both views remain valid until their
result is released. An application can query the loaded model for this Task
independently of the image-and-words document feature Task.

## Versions and extension

Core and Task table versions are negotiated independently. Only v1.0 is
implemented now. A successful query reports the exact requested table version;
an unknown version returns `TRTMC_VERSION_MISMATCH`, not an older fallback.

- A family can add an optional Config key using an existing value kind without
  changing shared layouts. It must declare, validate, consume and test that key.
- A family can implement another existing Task without changing core bindings.
  Its loaded-model declaration and implementation must both exist.
- A new required input/output or lifecycle needs a separate reviewed Task
  contract, not an arbitrary JSON/Config operand or a claimed Cartesian product
  of existing modalities.
- After stable publication, existing layouts and array-element strides remain
  fixed. Additive table operations need a new negotiated table revision while
  retaining the published revision; breaking layouts or meanings need a new
  major contract. Do not append fields to array elements in place.

Header-only ranking and quantile-summary helpers operate on existing results;
they do not add another model call. A median derived from quantiles is not the
model's independent point estimate. Class scores may have neither labels nor a
vocabulary identity: they then use model-local class ordinals. Complete scores,
their original order and `score_kind` remain available without invented names or
normalization. Empty identities do not imply matching class order across models;
provided label arrays must still match the score count.

Latent token logits may have an empty vocabulary identity when only the model's
token order is known. All matrix values are still returned; dimensions and
storage length remain checked. Empty identity does not establish matching token
order across models; families must not invent an identity or hash merely to
return their logits.

## Migration boundary

The older `load_task()` and `trtmc/task.h` interfaces remain release-coupled
implementation paths only while existing families are migrated. Applications
select the old or semantic path from the bundle's primary Task before execution;
an SDK failure never retries an older method. This is not a compatibility ABI
promise. Existing CLI commands, examples and benchmark workloads remain usable
for their existing families during that conversion.

The SDK has more Task contracts than the CLI and benchmark frontends have
commands. Do not infer frontend support from the presence of a C table. A
migration preserves its existing workload and tests; a newly introduced
application workload is a separate frontend change. See
[Add a Model Family](../extend/add-model-family.md) for the family-only checklist.

### Monocular relative depth

A bundle that advertises `image_to_relative_depth` v1.0 accepts one contiguous
RGB image. The public C table `trtmc_image_to_relative_depth_api_v1` and C++
`model.task<trtmc::ImageToRelativeDepth>()` expose the same operation. The result
owns a row-major float32 matrix with the original image height and width. Larger scores
indicate nearer points within that image. Scale and offset are uncalibrated, and
finite scores may be negative. Keep the result alive while reading the matrix. The `depth` CLI command and benchmark operation
return the same raster, height and width.

### Existing object-detection bundles

Bundles whose header task is `object_detection` expose the existing
`IObjectDetection` runtime interface. The family owns its score calibration and
returns only the boxes it keeps. Until that family migrates to the SDK, use its
release-coupled runtime headers:

```cpp
#include <trtmc/runtime/family_loader.h>
#include <trtmc/task.h>
#include <stdexcept>

auto task = trtmc::load_task("detr-resnet-50.bundle", "/opt/trtmc/lib");
auto* detector = dynamic_cast<trtmc::IObjectDetection*>(task.get());
if (detector == nullptr) throw std::runtime_error("not an object-detection bundle");
auto result = detector->detect(pixels.data(), height, width);
```

The loader verifies that `ITask::task()` exactly matches the bundle header.
The command-line equivalent is:

```text
trtmc detect detr-resnet-50.bundle --runtime-root /opt/trtmc/lib --image input.jpg
```

`load_task()` lives in `libtrtmc_runtime.so`; bundle reading and engine
primitives live in `libtrtmc_core.so`. A family factory receives a
`FamilyContext` containing a `const BundleReader&` and an abstract `IBackend&`.
The reader exposes immutable metadata and on-demand section reads only. The
factory must copy the lightweight reader into its pipeline if it will read a
section after the factory returns; it must never retain the context reference.

### Video classification bundles

The release-coupled `IVideoClassification` Task accepts an ordered
`VideoClassificationRequest::frames` sequence of `VideoFrameView` objects.
Frames carry interleaved RGB bytes or RGB floats in [0,1], explicit scalar
counts, and source dimensions. The caller owns storage throughout `classify()`.
The family validates supported clip geometry and returns `ClassificationResult`
with class logits, a top-class index and its score. The CLI equivalent uses
`classify-video` with repeated `--frame FILE` arguments in time order.

### Document encoding bundles

The release-coupled `IDocumentEncoding` Task accepts a `DocumentEncodingRequest`
with token IDs, normalized page rectangles, and optional attention and segment
IDs. `DocumentEncodingResult` returns token-major features, a pooled vector,
and explicit token and feature dimensions. The family owns vocabulary,
geometry and supported-length validation. Keep a loaded Task alive while using
it, as with the other `load_task()` interfaces.

### Audio feature bundles

The release-coupled `IAudioFeatureExtractor` Task accepts `AudioFeatureRequest`
with an interleaved PCM span, sample rate and channel count. The caller retains
sample storage throughout `extract()`. `AudioFeatureResult` returns frame-major
features with frame count, feature width, sample rate and frame stride in PCM
samples. The family owns supported formats, preprocessing and frame semantics.

### Multi-vector retrieval Task

`IMultiVectorRetrieval::embed_query(query)` and
`embed_document(rgb_pixels, height, width)` return `MultiVectorEmbeddingResult`.
The image span contains interleaved RGB floats in [0,1]. The result contains
`num_vectors` rows of `dim` floats in row-major `data`. This preserves token-level
representations for late-interaction retrieval. Family code owns input formatting,
normalization, limits, and model execution.

### Forecasting with time and static features

`IConditionalTimeSeriesForecast::forecast(const ConditionalForecastRequest&)`
returns a `ForecastResult`. Its request borrows past values, an optional observed
mask, past and future `ForecastFeatureMatrix` values, static int32 category IDs
and static float features. Each feature matrix contains a row-major float span
and explicit row and column counts. An empty observed mask means every past
value is observed. The family validates feature meanings, shapes and category
ranges. Borrowed spans remain valid until the synchronous call returns.

### Keypoint detection bundles

The release-coupled `IKeypointDetection` Task accepts `KeypointDetectionRequest`
with an interleaved RGB float span, source dimensions and optional pixel-space
regions. The caller retains image storage throughout `detect_keypoints()`.
`KeypointDetectionResult` contains instances with source-space coordinates,
scores, labels and corner-form regions. The family owns region defaults,
preprocessing, point semantics and confidence calibration.

### Video-language generation Task

`IVideoLanguageGeneration::generate_video(prompt, frames, config)` takes an
ordered span of `VideoFrameView` and a `TextGenerationConfig`, returning
`TextResult`. Each frame carries RGB byte or float storage, an element count,
height, width, and format. Frame limits, preprocessing, prompting, and model
execution belong to the family.

### Audio, video, and text embedding Task

`IAudioVideoTextEmbedding` exposes `embed_text(text)` and
`embed_audio_video(mono_samples, sample_rate, frames)`, returning `EmbeddingResult`.
The media method takes a mono PCM span and ordered `VideoFrameView` values.
Callers synchronize the inputs and select the frames. The family defines its
supported profiles and handles preprocessing, hidden-state alignment, and model execution.

## Audio diffusion generation

`IAudioDiffusionGeneration::generate_audio(prompt, config)` returns `AudioResult`
with interleaved floating-point PCM samples, sample rate, channel count, and total
scalar sample count. `AudioDiffusionConfig` carries `num_steps`,
`duration_seconds`, `guidance_scale`, `seed`, `negative_prompt`, and optional
`initial_latents`. Zero steps or duration and guidance minus one select family
defaults. When the family generates the initial latents, seed minus one uses
fresh entropy and nonnegative values make generation reproducible. Supplied
initial latents take precedence over the seed and allow identical diffusion
inputs across implementations. Families validate duration, sampling, and
latent tensor profiles.
