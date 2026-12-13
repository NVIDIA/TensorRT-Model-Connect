# Voice Isolator

This family implements foreground voice isolation for the published offline
`inworld/voice-isolator` checkpoint. It exposes the public native
`trtmc::AudioToAudio` Task and returns mono float PCM.

## Supported profile

* Checkpoint: `inworld/voice-isolator@9b0285b3fe8403aa8e2f1dbb2165a80a4294c970`,
  `denoiser.safetensors`, 64,047,112 parameters.
* FP32 TensorRT, batch one, tensor/context parallel size one.
* Exactly 384,000 finite mono samples in `[-1,1]`, with an explicit 48,000 Hz
  rate, one 8-second offline window.

Other lengths, streaming/realtime checkpoints, multichannel audio, resampling,
long-clip overlap processing, quantization and mixed precision are rejected
or outside this initial profile. Output samples are not clipped.

Discovery uses the official snapshot's exact `denoiser.safetensors` and
`denoiser_realtime.safetensors` sentinels. Keep both filenames in a complete
local snapshot; the builder reads only the offline weights. It validates their
embedded metadata and exact configuration rather than matching the repository
name or using source-code defaults. Its manifest declares the safetensors file
and metadata key containing the embedded configuration. Generic shared staging
extracts that JSON into a unique overlay and links the other files from the
resolved snapshot. Shared staging requires `config.json` or `model_index.json`,
unless the manifest declares a family-owned config source; in that case it
checks the declared safetensors file before handing the snapshot to the family.
The family validates and extracts the embedded JSON before building. Neither
stage modifies the Hugging Face cache or executes family code while credentials
are present.

## Build and run

Install the family requirements for the official validation reference:

```bash
python -m pip install -r families/voice_isolator/requirements.txt
```

With `core/builder` and the repository root on `PYTHONPATH`:

```python
from pathlib import Path
from tensorrt_model_connect import BuildRequest, build

build(
    BuildRequest(
        model_dir=Path("/models/voice-isolator"),
        output_path=Path("voice-isolator.bundle"),
        family="voice_isolator",
        task="audio_to_audio",
        precision="fp32",
    )
)
```

Build `trtmc_model_voice_isolator` and the TensorRT backend using the source
build guide. Load the bundle with `trtmc::Model::load` and call
`model.task<trtmc::AudioToAudio>().run(...)` with 384,000 mono samples and an
explicit 48,000 Hz rate.
Calls on one Task are serialized; each call starts with fresh Mamba state.

The native frontend computes the centered periodic-Hann STFT, the TensorRT
graph computes band encoders, dual-path attention/Mamba and decoder outputs,
and the native backend applies the bounded complex correction and ISTFT.
All mathematical topology, checkpoint mapping and orchestration remain in this
family. There are no family-specific GPU kernels or imports from other families.

## Validation

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest -q \
  -m 'not gpu and not trt' families/voice_isolator/tests
ctest --test-dir "$TRTMC_NATIVE_BUILD_DIR" -R '^voice_isolator_dsp$' --output-on-failure
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest -q \
  families/voice_isolator/tests/test_graph.py
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest -q \
  families/voice_isolator/tests/test_e2e.py \
  --e2e-testcase voice-isolator-v1-offline-fp32
```

Set `TRTMC_VOICE_ISOLATOR_MODEL_DIR` to a compatible local snapshot. E2E
evidence marks an override's Hugging Face revision as unverified.
Set `TRTMC_RUNTIME_ROOT` to the built runtime DSOs, and `TRTMC_NATIVE_BUILD_DIR`
to their native build directory. Set `TRTMC_E2E_ARTIFACT_DIR` to retain the
standard structured evidence. The E2E builds the bundle and native consumer,
compares complete synthetic and silent waveforms against the official model,
checks concurrent calls and repeatability, and rejects unsupported requests.

These checks establish numerical execution on the specified profile. They do
not measure real-recording denoising quality, speaker preservation, streaming
latency, serving throughput or performance against the official implementation.

Rebuild the family DSO and bundle when adopting graph/runtime changes. The
publisher's Apache-2.0 implementation supplies the validation reference; see
`NOTICE` for provenance.
