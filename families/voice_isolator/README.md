# Voice Isolator

This family implements foreground voice isolation for the published offline
`inworld/voice-isolator` checkpoint. It exposes the public native
`trtmc::AudioToAudio` Task and returns mono float PCM.

## Supported profile

* Checkpoint: `inworld/voice-isolator@9b0285b3fe8403aa8e2f1dbb2165a80a4294c970`,
  `denoiser.safetensors`, 64,047,112 parameters.
* fp16 (default) or FP32 TensorRT, batch one, tensor/context parallel size one.
* Exactly 384,000 finite mono samples in `[-1,1]`, with an explicit 48,000 Hz
  rate, one 8-second offline window.

Other lengths, streaming/realtime checkpoints, multichannel audio, resampling,
long-clip overlap processing, quantization other than FP8 and mixed precision are rejected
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

## Precision

| `--precision` | float16 | float32 |
|---|---|---|
| `fp16` (default) | band encoders, transformer blocks, Mamba input projections, convolutions and step projections, decoder heads | layer-norm statistics, exclusive self-attention projection, selective scan, Mamba output path, bidirectional output projection, engine input and output |
| `fp32` | none | everything (TF32 off) |

The Mamba outputs exceed the float16 range, so their path stays float32 (an
all-fp16 plan returns NaN). TensorRT 11.5, one 8 s window, 24 noisy LibriSpeech
test-clean mixtures (speech plus white noise or babble at 0, 5 and 10 dB SNR)
against the official FP32 network:

| | B200 FP32 | B200 fp16 | B300 FP32 | B300 fp16 |
|---|---|---|---|---|
| Engine | 127.8 ms | 58.0 ms | 120.4 ms | 55.1 ms |
| Request (GPU STFT/ISTFT included) | 128.9 ms | 58.9 ms | 121.7 ms | 56.4 ms |
| SNR vs FP32 reference, worst mixture | 120 dB | 53.7 dB | 125 dB | 54.5 dB |
| Plan | 250 MiB | 146 MiB | 250 MiB | 153 MiB |

The SI-SDR against the clean speech (12.82 dB for the reference, 5.0 dB for the
input) changes by less than 0.02 dB on every mixture. The fp16 E2E case requires
an SNR of at least 35 dB and an absolute error of at most 0.002 on the synthetic
input (measured 40.9 to 41.9 dB and 5.2e-4).

## FP8

`--quantization fp8` (with `--precision fp16`) runs the `in_proj` and `out_proj`
projections of every forward and backward Mamba block (24 projections) as
`Quantize -> Dequantize -> MatMul` with an FP8 weight. The weights are quantized at
build time from the original checkpoint (one scale per output row, `amax / 448`); no
FP8 weights are stored. The static input scales were calibrated once with
`calibrate_fp8_scales.py` (max of `|input|` over 64 noisy LibriSpeech clean validation
mixtures) and are read from `fp8_activation_scales.json`; an unknown checkpoint is
an error. The default build stays unquantized.

TensorRT 11.5, one 8 s window, 24 noisy LibriSpeech test-clean mixtures against the
official FP32 network:

| | B200 fp16 | B200 FP8 | B300 fp16 | B300 FP8 |
|---|---|---|---|---|
| Engine | 58.0 ms | 49.4 ms (1.17x) | 55.1 ms | 47.2 ms (1.17x) |
| Request (GPU STFT/ISTFT included) | 58.9 ms | 50.3 ms | 56.4 ms | 48.6 ms |
| SNR vs FP32 reference, worst mixture | 53.7 dB | 38.7 dB | 54.5 dB | 39.3 dB |
| SI-SDR change vs reference, mean / worst | -0.001 / -0.02 dB | -0.005 / -0.12 dB | -0.001 / -0.02 dB | -0.010 / -0.22 dB |
| Plan | 146 MiB | 117 MiB | 153 MiB | 123 MiB |

The reference improves the SI-SDR against the clean speech from 5.0 dB to 12.8 dB.
Quantizing the transformer blocks as well ran at 0.99x to 1.02x of this build and
doubled the error, so they stay fp16. The FP8 E2E case requires an SNR of at least 15 dB and an
absolute error of at most 0.01 on the synthetic input (measured 20.2 to 21.7 dB and
6.1e-3; the synthetic input is not speech, so its output is small); builds with every
input scale times 0.3 or 0.1 fail it.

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
        precision="fp16",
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
  --e2e-testcase voice-isolator-v1-offline-fp16,voice-isolator-v1-offline-fp32,voice-isolator-v1-offline-fp8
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
