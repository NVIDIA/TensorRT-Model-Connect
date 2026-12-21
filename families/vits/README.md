# English MMS-TTS

This family builds `facebook/mms-tts-eng` revision
`c71de0fe7204c83f1c10820a7d696d0b450048ba` for the public `TextToSpeech`
Task. The selected profile uses FP32, batch size one, tensor parallel size one,
128 character/blank tokens, and at most 1024 acoustic frames. Output is mono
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
checkpoint must match all sample counts and its waveform at absolute tolerance
`5e-4` and relative tolerance `1e-4`. Tests cover multiple texts, seeds, dynamic
lengths, repeated requests, and recovery after invalid input. Native token IDs
must match the upstream tokenizer exactly; CPU normal samples are checked at
absolute/relative tolerance `2e-6` across scalar, vector, and tail lengths.
