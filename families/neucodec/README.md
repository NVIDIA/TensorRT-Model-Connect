# NeuCodec decoder

This family implements the **decode-only** `neuphonic/neucodec` path:
one FSQ codebook of integer audio tokens to 24 kHz mono PCM through
`audio_codebook_tokens_to_audio`. It is the first slice of
[issue #2769](https://github.com/NVIDIA/TensorRT-Model-Connect/issues/2769),
which also requests audio input. It does not complete that issue.

## Checkpoint and access

- Model: `neuphonic/neucodec`.
- Revision: `a940021324df13a07f44185f0a17c6dac3698179`.
- Format: Transformers `model_type: neucodec`, FP32 safetensors, single file
  or an indexed shard set. The legacy `pytorch_model.bin` format is not loaded.
- Reference: `transformers==5.24.0`, `NeuCodecModel.decode` in eager FP32.
- The [model page](https://huggingface.co/neuphonic/neucodec) requires access
  approval. Obtain access with your own Hugging Face account and cache the
  pinned snapshot before running the checkpoint E2E. Credentials and weights
  are not included in this repository.

## Supported profile

| Property | Value |
|---|---|
| Precision | FP32; TF32 disabled |
| Input | One codebook, codebook-major int32 IDs in `[0, 65536)` |
| Frame rate | 50 codec frames per second |
| Frame count | Fixed at build time, 1–250; default 50 |
| Output | Owned float32 mono PCM at 24000 Hz, 480 samples per frame |
| Batch / GPUs | One / one |

The frame count must match exactly. The runtime does not pad, truncate,
resample, clip PCM, or interpret IDs as text. Long histories cannot be split
and decoded independently with equivalent semantics: attention and GroupNorm
depend on the complete supplied history. Streaming is not implemented.

All learned operations and waveform reconstruction are in one TensorRT graph:
mixed-radix FSQ lookup, learned projections, convolutional ResNets, bidirectional
Transformer blocks, and the ISTFT head. GroupNorm reduces over both channels
within each group and time. RoPE follows the reference's unusual head-index
convention rather than rotating along the sequence axis. ISTFT uses real
Fourier matrix products, four shifted overlap-add streams, a periodic Hann
window, and the cropped squared-window envelope. TensorRT owns execution
lowering; no custom GPU kernels or PyTorch runtime fallback are used.

## Build and validate

Install `families/neucodec/requirements.txt` in the selected family environment.
Build `trtmc_backend_trt`, `trtmc_model_neucodec`,
`test_neucodec_runtime`, and `test_neucodec_pipeline` with
`TRTMC_BUILD_FAMILIES=neucodec` and `TRTMC_BUILD_TESTS=ON`.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest families/neucodec/tests -q

TRTMC_NATIVE_BUILD_DIR=/absolute/build \
TRTMC_RUNTIME_ROOT=/absolute/build \
PYTHONPATH=core/builder:apps/benchmark:. \
python3 -m pytest families/neucodec/tests/test_e2e.py --e2e-model neucodec -q
```

An explicitly selected checkpoint test requires CUDA, the native public-API
consumer, and the exact cached checkpoint; unavailable prerequisites fail the
test rather than skipping it. It compares full waveforms on identical token
histories against the independent upstream decoder with both maximum absolute
error `<= 1e-4` and SNR `>= 60 dB`. These are required gates, not claims of
measured checkpoint accuracy.

`test_gpu.py` separately constructs small, randomly initialized upstream
decoder modules and compares native public-API execution at 1, 7, and 50
frames. This establishes architecture and integration behavior only. It does
not establish trained-checkpoint accuracy, speech quality, or performance.

## Remaining work

Real-checkpoint qualification is pending gated checkpoint access. No trained
checkpoint accuracy, audio-quality, latency, or throughput result is claimed.

The encoder, semantic feature extraction, PCM-to-codebook output, and complete
audio reconstruction are out of scope for this decoder slice. The existing
`speech_to_speech_response` Task describes a conversational response, so it
must not be reused for codec reconstruction. Audio encoding / reconstruction
requires an appropriate shared semantic Task contract before expanding this
family to complete #2769. FP16, BF16, quantization, batching, dynamic lengths,
stereo, and tensor/context parallelism are unsupported.

See `NOTICE` for reference and model provenance.
