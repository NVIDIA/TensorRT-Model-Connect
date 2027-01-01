# English MMS-TTS

This family builds `facebook/mms-tts-eng` revision
`c71de0fe7204c83f1c10820a7d696d0b450048ba` for the public `TextToSpeech`
Task. The selected profile uses fp16 synthesis by default (see Precision), batch
size one, tensor parallel size one, 128 character/blank tokens, and at most 1024
acoustic frames. Output is mono
16 kHz float PCM. The published speaking rate and noise scales remain fixed.

The conditioning engine owns the relative-position text encoder and stochastic
duration predictor, including its inverse rational-quadratic splines. A second
engine owns prior sampling, residual coupling flows, and HiFi-GAN synthesis.
Its frame dimension is dynamic, so padding cannot leak into waveform edges.
All model math runs through TensorRT. The native runtime owns character
normalization, seeded CPU noise, duration alignment, and request validation.

The `seed` configuration field defaults to zero. Repeated requests reset both
noise draws to the same request-local stream. The selected checkpoint supports
English; language may be absent, `en`, or `eng`. Empty normalized text and text
or predicted durations beyond the bundle capacities are rejected.

Install `requirements.txt` and `tests/requirements.txt`. Native builds require
ICU development headers and libraries. Build `trtmc_model_vits`, `vits_e2e`,
`vits_tokenizer`, and `vits_noise`. Set `TRTMC_RUNTIME_ROOT` to the build directory
and `TRTMC_VITS_MODEL_DIR` to the pinned local checkpoint.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python3 -m tools.model_ci validate
PYTHONPATH=core/builder:apps/benchmark:. python3 -m pytest \
  families/vits/tests --e2e-model vits -q
```

The selected test uses unmodified Transformers 5.3.0 and Torch 2.12 CPU FP32 as
the oracle. Small-model conditioning, durations, flows, and waveforms must match
at absolute/relative tolerance `5e-5`, with exact integer durations. The real
checkpoint must match all sample counts in both cases. The FP32 case
(`mms-tts-eng-fp32`) must match the waveform at absolute tolerance `5e-4` and
relative tolerance `1e-4`; the fp16 case (`mms-tts-eng-fp16`) must reach a
waveform SNR of at least 20 dB against the same oracle and stay within absolute
error `0.3` on every sample (measured: 27.5 to 38.6 dB, at most 0.12). Tests cover multiple texts, seeds, dynamic
lengths, repeated requests, and recovery after invalid input. Native token IDs
must match the upstream tokenizer exactly; CPU normal samples are checked at
absolute/relative tolerance `2e-6` across scalar, vector, and tail lengths.

## Precision

`--precision fp16` (the default) runs the synthesis engine's residual coupling
flows and HiFi-GAN in fp16. Prior sampling, the conditioning engine (text
encoder and stochastic duration predictor) and every engine input and output
stay FP32, so the integer durations, and with them the waveform length, are the
same as in the FP32 build, and the native runtime is unchanged.
`--precision fp32` builds the previous engines.

GPU time per request (CUDA events, conditioning engine at 128 tokens plus the
synthesis engine), TensorRT 11.5:

| GPU | Frames (audio) | FP32 ms | fp16 ms | Speed-up |
|---|---|---|---|---|
| B200 | 256 (4.1 s) | 7.19 | 2.22 | 3.2x |
| B200 | 1024 (16.4 s) | 20.77 | 3.34 | 6.2x |
| B300 | 256 (4.1 s) | 6.77 | 2.03 | 3.3x |
| B300 | 1024 (16.4 s) | 19.86 | 3.08 | 6.4x |

The synthesis plan shrinks from 87 MiB to 44 MiB. The FP32 conditioning engine
takes 1.06 to 1.15 ms of each request.

Quality on 12 held-out sentences with 2 seeds each (13 to 323 frames), with the
same conditioning and noise as the FP32 engine: waveform SNR against the FP32
engine is 27.5 dB at the lowest and 38.1 dB on average, log-mel L1 distance
0.11, no non-finite sample. Transformers fp16 against Transformers FP32 on the
same inputs gives 30.8 dB, 39.8 dB and 0.10.
