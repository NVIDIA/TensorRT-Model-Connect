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

New bundles select `audio_to_codec_tokens`. Its owned result carries two codebooks of 20 frames, the original PCM length and codec identity. Pass the complete packet to `codec_tokens_to_audio` to decode. Both Tasks are accessible from the public C11 and C++17 SDKs. Existing `audio_codec` bundles also expose the two Tasks when loaded with the updated runtime.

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
