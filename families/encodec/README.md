# EnCodec 24 kHz

The FP32 profile targets `facebook/encodec_24khz` at revision
`c1dbe2ae3f1de713481a3b3e7c47f357092ee040`, using Transformers 5.3.0 as the
unmodified reference. It encodes one mono 6400-sample waveform at 24000 Hz into
two 1024-entry codebooks with 20 frames. This is the checkpoint's default
1.5 kbps setting. The first profile has a fixed input duration and rejects
other sample counts, formats, and codebook selections.

The family owns causal reflection padding, weight-normalized SEANet convolutions,
residual blocks, both two-layer LSTMs, Euclidean residual quantization, and the
waveform decoder. TensorRT loops express recurrent state updates and reset
their initial states on each request. All neural math executes in TensorRT;
the native runtime requires no Python, Torch or custom GPU kernels.

Native `IAudioCodec` requests and codebook payloads preserve integer indices,
PCM format, original audio length, and codec/profile identity. Decoding checks
all metadata and index bounds before execution. Returned vectors own storage.

```
trtmc encode-audio encodec.bundle --input input.wav --output codes.json
trtmc decode-audio encodec.bundle --input codes.json --output decoded.wav
```

Small model tests compare every encoder, recurrent and decoder stage at `5e-5`
absolute and relative tolerance. Real checkpoint tests require exact codebooks
and full PCM agreement at `5e-4` absolute / `1e-4` relative tolerance for speech,
tones, chirp, silence and repetition, plus recovery after invalid requests and
WAV/JSON CLI round trips.

Build `trtmc`, `trtmc_backend_trt`, `trtmc_model_encodec` and `encodec_e2e`, then
run `pytest families/encodec/tests --e2e-model encodec -q` with
`TRTMC_ENCODEC_MODEL_DIR`, `TRTMC_RUNTIME_ROOT` and `TRTMC_BINARY` set.
Quantization, mixed precision, sharding, dynamic KV caching, text, image, video,
stereo, chunk overlap, and amplitude normalization are outside this profile.

## Quantization

FP8 and NVFP4 are not used, and no quantized engine was built or measured on
GPU for this family; the build accepts only fp32 and rejects quantization.
Weight quantization does not fit this codec:

- `facebook/encodec_24khz` has 23.3M fp32 weights (about 93 MB, about 0.01 ms
  to read at about 8 TB/s). At one request the engine is not bound by weight
  reads.
- The work per request is small. The 6400-sample input is reduced by strides
  2, 4, 5 and 8 to 20 frames; the convolutions run on 6400 positions with 32
  channels at the start and on 20 positions with 512 channels at the end. The
  two-layer LSTMs of the encoder and decoder run as TensorRT loops over 20
  frames, one step at a time; FP8 does not shorten that chain.
- The encoder output is discrete: each frame picks the nearest of 1024
  codebook entries, twice. The tests require exact codebook indices, and a
  small change of the encoder output can pick another entry.
- The closest precedent is `mimi`, another codec with SEANet convolutions,
  whose README explains the same decision.
- NVFP4: TensorRT has no FP4 convolution, and the LSTM and codebook steps are
  not GEMMs that 4-bit weights could speed up.
