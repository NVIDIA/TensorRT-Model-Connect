# Descript Audio Codec

The FP32 profile targets `descript/dac_44khz` at revision
`c1bc521685adf9cfe247bc39a5ca58917eda1ac4`, using Transformers 5.3.0 as the
unmodified reference. It supports one mono waveform of 1..65536 samples at
44100 Hz with all nine 1024-entry codebooks. The native codec pads the right
edge with zeros to a multiple of 512, preserves the original audio length, and
trims decoded PCM to that length. It rejects other formats and codebook counts.

Family-owned TensorRT graphs implement the dilated residual encoder, Snake
activations, factorized normalized residual quantizers, and transposed-convolution
decoder. Encoding preserves the upstream maximum-score expression and eval-mode
straight-through arithmetic. Decoding reconstructs the waveform from integer
codebooks. TensorRT executes all neural math, without custom GPU kernels or
Torch inference in the native runtime.

C11 and C++17 clients call `audio_to_codec_tokens` to encode interleaved float32 PCM and
`codec_tokens_to_audio` to decode the returned packet. The default is nine codebooks, and
`num_codebooks=9` selects the same profile explicitly. The packet carries the PCM format,
codebook-major integer indices, original audio frame count and opaque codec identity. Its
encoded result owns the packet storage. Keep that result alive while passing its packet to the
decoder. The runtime also loads earlier `audio_codec` bundles with a valid bundle-specific
identity and retains their native `IAudioCodec` interface.
The family validates identity, rate, channels, dimensions, length and every
index before decoding. Returned token and waveform vectors own their storage.

Each bundle build stores a fresh `dac-44khz-fp32:bundle-v1:` UUID with its pair
of plans. Tokens are portable between copies of that bundle. Independently
built bundles always have different identities, including builds from the same
weights; decoding rejects their tokens before inference. Rebuilding therefore
requires re-encoding tokens. Older bundles with the unverified revision-only
label must also be rebuilt, and their tokens must be re-encoded.

```
trtmc encode-audio dac.bundle --input input.wav --output codes.json
trtmc decode-audio dac.bundle --input codes.json --output decoded.wav
```

Tests require exact integer codes and full waveform agreement at `5e-4` absolute
and `1e-4` relative tolerance for speech, tones, a chirp, silence, and repetition.
Small nondegenerate model stages use `5e-5` absolute and relative tolerance.
Native checks cover rejection recovery, codebook identity and metadata; generic
CLI tests cover PCM channel preservation and integer parsing bounds.

Build `trtmc`, `trtmc_backend_trt`, `trtmc_model_dac` and `dac_e2e`, then run
`pytest families/dac/tests --e2e-model dac -q` with `TRTMC_DAC_MODEL_DIR`,
`TRTMC_RUNTIME_ROOT` and `TRTMC_BINARY` configured. Quantization, mixed precision,
sharding, dynamic KV caches, text, image and video profiles are rejected.
