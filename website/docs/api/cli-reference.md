---
title: CLI Reference
---

Building and native execution use separate entry points. The Python module
builds bundles; the `trtmc` executable inspects and runs them.

## Family commands

Migrated families provide their own command and option declarations. Discover
them without loading a model:

```bash
python -m tensorrt_model_connect bert --help
python -m tensorrt_model_connect boltz2 prepare-structure --help
trtmc bert encode --help
```

For example, BERT owns its build options:

```bash
python -m tensorrt_model_connect bert build google-bert/bert-base-uncased \
  --output bert.bundle --precision fp32
```

See [Family-Owned CLI Commands](../extend/family-cli.md) for the declaration
and migration contract. The existing entry points below remain available
during the migration.

## Build a bundle

```bash
python -m tensorrt_model_connect build MODEL -o OUTPUT.bundle [OPTIONS]
```

`MODEL` is a Hugging Face model ID or a local snapshot directory. `--output`
is required.

- **Built-in discovery (default, without `--family-dir`)**: A remote model is
  downloaded at `--revision` when supplied. The resolver reads root model
  metadata and requires exactly one dependency-free `families/*/support.py` to
  claim it (or uses `--family NAME`), then imports only the selected family's
  `model.py` and calls `build(request, writer)` once. Family resolution errors
  print `trtmc: error: ...` to stderr and exit with status `2`.
- **External BYOM dispatch (`--family-dir PATH`)**: Local checkpoint resolution
  only — `MODEL` must be an existing local directory and the builder itself
  never imports or contacts `huggingface_hub`. Selected external Python modules
  execute in-process, so callers remain responsible for trusting that code and
  enforcing process or network isolation. `--family-dir` is mutually exclusive
  with `--family` and `--revision`. Preflight errors (invalid paths, built-in
  name collisions, overlapping directories, malformed metadata, or unsupported
  model/task including `--task ""`) print `trtmc: error: ...` to stderr and exit
  with status `2`. Failures inside external `model.py` abort without overwriting
  `--output`.

### Build options

| Option | Contract |
| --- | --- |
| `-o`, `--output PATH` | Required output bundle path. |
| `--family NAME` | Select one compatible built-in family instead of automatic resolution. |
| `--family-dir PATH` | Load one explicit out-of-tree family directory (`support.py` + `model.py`). Strictly local (never contacts Hugging Face Hub), mutually exclusive with `--family` and `--revision`. See [Bring Your Own Model](../extend/bring-your-own-model.md). |
| `--task TASK` | Override the family-owned default with another task declared by that family. |
| `--revision REVISION` | Hugging Face revision used for snapshot download. |
| `--precision fp16\|bf16\|fp32` | Requested build precision; defaults to the selected family's `default_precision` (typically `fp32`). The family must support or reject it. |
| `--backend trt\|trt_rtx` | Bundle backend identity; default is `trt`. |
| `--max-sequence-length N` | Optional family-consumed sequence bound. |
| `--image-height N`, `--image-width N` | Optional image build dimensions. |
| `--video-num-frames N` | Optional video frame count. |
| `--max-batch-size N` | Maximum build batch; default is `1`. |
| `--tensor-parallel-size N` | Requested TP size; default is `1`. |
| `--context-parallel-size N` | Requested CP size; default is `1`. |
| `--quantization NAME` | Family-owned quantization selection. |
| `--fp32-layer INDEX` | Keep one family-local layer in FP32; repeatable. |
| `--dynamic-kv-cache` | Request the direct dynamic-KV build path from a compatible family. |
| `--verbose` | Enable verbose family/TensorRT build output. |

There are no compatibility aliases, configuration registries, graph-selection
subcommands, automatic fallbacks, or default output-name derivation. An
unsupported request fails in its owning family.

## Inspect a bundle

```bash
trtmc inspect MODEL.bundle
trtmc version
```

`inspect` accepts exactly one path and prints the format, family, task,
backend, section bounds, and the core
[build provenance](../architecture/bundle-format.md#build-provenance), which is
`null` for a bundle built without it. Family-owned section payloads are not
decoded.

## Run a bundle

Every execution command has this shape:

```bash
trtmc COMMAND MODEL.bundle [--runtime-root DIR] [OPTIONS]
```

Without `--runtime-root`, the CLI loads the backend and family DSOs named by
the bundle from the directory containing the active `libtrtmc_runtime.so`. An
explicit root must contain both the backend DSO and the selected family DSO.
The CLI never searches the current directory, environment variables, or a
fallback runtime. Common load options are:

| Option | Contract |
| --- | --- |
| `--runtime-root DIR` | Exact DSO root; defaults to the active runtime directory. |
| `--kv-cache-size BYTES\|GB\|GiB` | Runtime-sized KV capacity for a compatible bundle. |
| `--runtime-cache PATH` | TensorRT-RTX cache path; rejected by the standard TensorRT backend. |
| `--cuda-graphs` | Enable TensorRT-RTX CUDA graphs; rejected by the standard backend. |
| `--byok-library DSO`, `--byok-function NAME`, `--byok-name NAME` | Load one TVM-FFI BYOK binding. All three are required together. |

### Task commands

| Task | Command and primary inputs |
| --- | --- |
| Text or vision-language generation | `run` with `--prompt`, and optional `--image` |
| Encoding and embedding | `encode --text TEXT`, `encode-document --input JSON`, `embed --text TEXT` |
| Reranking | `rerank --query TEXT --document TEXT` |
| Keypoint detection | `detect-keypoints --image PATH [--regions JSON]` |
| Classification and features | `classify --image PATH`, `classify-video --frame PATH` (repeat for each frame), `extract-features --image PATH` |
| Stereo and geometry | `disparity --left PATH --right PATH`, `geometry --image PATH --output DIR` |
| Segmentation | `segment --image PATH`, `segment-prompted --image PATH` with text or point prompt, `video-segment --frame PATH --prompt TEXT` |
| Audio | `extract-audio-features --input WAV`, `generate-audio-diffusion --prompt TEXT --output PATH`, `generate-audio --prompt TEXT --output PATH`, `speak --input WAV --output WAV`, `speech-session --input WAV` |
| Audio codecs | `encode-audio --input WAV --output CODES.json [--num-codebooks N]`, `decode-audio --input CODES.json --output WAV` |
| Transcription | `transcribe --input WAV`, repeatable-input `transcribe-batch`, or `transcribe-streaming --input WAV` |
| Image and video generation | `generate-image`, `generate-image-batch`, or `generate-video`, each with the command-specific prompt/output options |
| Numeric tasks | `solve --branch F32 [--trunk F32]`, `forecast --input F32 [--mask F32]` |
| Robotics and world models | `control --image PATH --state F32`, `generate-world --prompt TEXT --image PATH --output DIR` |

Audio codec bundles expose the native `IAudioCodec` Task. Encoding preserves
interleaved PCM channel and sample-rate metadata and returns codebook-major
integer indices. The JSON payload also carries the original audio frame count
before padding and an opaque codec/profile identity. Decoding passes these
fields to the owning family, which validates its codebook identity, index
ranges, frame geometry, sample rate, and channel support. Zero codebooks selects
the family's declared default; the CLI does not infer a bitrate or resample audio.

Use token files only with bundles carrying the same family-validated codec
identity; the model recipe defines compatibility across builds. Both commands
limit input files to 8 MiB and write through an exclusively created descriptor
in a private staging directory. They replace the destination after the write
and checked close complete, preserving an existing output when writing fails.

`F32` inputs are raw binary float32 files. Media inputs are decoded by private
CLI code under `apps/cli/`; these file formats are not part of the C++ Task API.

### Text generation options

`run` accepts `--max-new-tokens`, `--temperature`, `--top-k`, `--top-p`,
`--min-p`, `--seed`, `--repetition-penalty`, `--use-chat-template true|false`,
`--enable-thinking true|false`, source/forced language token IDs, family-owned
text-diffusion replay inputs, and a paired `--lora-adapter` /
`--lora-adapter-id`. The loaded family decides which values it supports.

```bash
trtmc run qwen.bundle \
  --runtime-root /opt/trtmc/lib \
  --prompt "Hello" \
  --max-new-tokens 32 \
  --temperature 0 \
  --use-chat-template true \
  --enable-thinking false
```

### Transcription and generation options

Offline transcription accepts language/translation fields, beam size, length
penalty, punctuation, timestamps, input-duration limits, and segmented decode
controls. Streaming transcription instead accepts chunk size, attention
contexts, language, and a new-token bound.

Image/video generation accepts negative prompt, height, width, steps, seed,
guidance/CFG scale, and optional initial float32 latents. Audio generation and
speech commands expose only the options listed by their Task contracts in
`apps/cli/cli.cpp`.

Unknown commands, unknown command-specific options, duplicate options, task
interface mismatches, invalid values, and missing DSOs fail with a nonzero exit
status. Run `trtmc help` for the compiled executable's concise synopsis and
`python -m tensorrt_model_connect build --help` for the exact build parser.

`classify-video BUNDLE --frame first.png --frame second.png` preserves argument
order and returns `logits`, `top_class`, and `top_score` as JSON. Supply all
frames required by the family; each family owns its frame count and preprocessing.

`encode-document BUNDLE --input page.json` accepts `token_ids`, one normalized
`[left, top, right, bottom]` rectangle per token in `boxes`, and optional
`attention_mask` and `token_type_ids` integer arrays. The family owns token
vocabulary, length and mask validation. The output contains token-major
`token_features`, `pooled_features`, `tokens`, and feature width `dim`.

`extract-audio-features BUNDLE --input audio.wav` preserves the decoded sample
rate and channels for family validation and returns frame-major `features`,
`frames`, feature width `dim`, `sample_rate`, and the frame stride `hop_length`
in PCM samples. Each family owns supported audio formats and preprocessing.

### Multi-vector retrieval

`trtmc retrieve-embeddings BUNDLE --query TEXT` embeds a retrieval query.
Use `--image FILE` instead to embed a document image. Supply exactly one input.
The JSON result contains a row-major `data` array, `num_vectors`, and `dim`;
each row represents one vector. Input limits and formatting belong to the family.

### Conditioned time-series forecasting

`forecast-conditioned BUNDLE --input REQUEST.json` passes time features and static
features through `IConditionalTimeSeriesForecast`. The input contains univariate
`past_values`, optional `observed_mask`, rectangular `past_time_features` and
`future_time_features` matrices, and optional `static_categorical_features` and
`static_real_features` arrays. The past matrix has one row per past value; both
time matrices have the same number of columns. Category IDs are int32 integers.
The family owns feature meanings, category ranges and the forecast horizon.

```json
{
  "past_values": [1, 2, 3],
  "observed_mask": [1, 1, 1],
  "past_time_features": [[0, 1], [0.1, 1.1], [0.2, 1.2]],
  "future_time_features": [[0.3, 1.3], [0.4, 1.4]],
  "static_categorical_features": [7],
  "static_real_features": []
}
```

The response has `values` and `shape` fields. Consult the selected family's
profile for its required history, feature dimensions and output interpretation.

### Keypoint detection

`detect-keypoints BUNDLE --image input.png --regions regions.json` accepts an
optional JSON array of `[left, top, width, height]` regions in source-image pixels.
The output contains ordered `instances`, each with its `box` in corner form and
`keypoints` carrying `x`, `y`, `score`, and `label`. Coordinates refer to the source
image. The family defines default regions, supported geometry and point labels.

### Video-language generation

`trtmc describe-video BUNDLE --frame FIRST --frame NEXT --prompt TEXT`
passes frames in command-line order and returns generated text and token IDs.
Use `--max-new-tokens` to bound generation. The command accepts the common
sampling and chat options. Each family declares its supported options and frame profile.

### Audio, video, and text embeddings

`trtmc embed-av BUNDLE --text TEXT` returns the text embedding. Use
`--audio MONO_WAV --frame FIRST --frame NEXT` for a paired audio/video embedding.
Frames retain command-line order, and JSON contains `values` and `dim`.
Families define the supported audio and frame profiles.

### Audio diffusion generation

`trtmc generate-audio-diffusion MODEL.bundle --prompt TEXT --output AUDIO.wav`
invokes the audio-diffusion Task. Controls are `--negative-prompt TEXT`,
`--num-steps N`, `--guidance-scale X`, `--duration-seconds X`, and `--seed N`.
Zero steps or duration and guidance minus one select family defaults. When the
family generates its initial latents, seed minus one uses fresh entropy and
nonnegative seeds make those latents reproducible. `--initial-latents-raw FILE`
supplies a finite float32 latent tensor in the family's declared layout and takes
precedence over the seed. The family validates supported profiles before running.
Output is interleaved float32 PCM WAV and the JSON response includes
`sample_rate`, `num_channels`, and total scalar `num_samples`.
