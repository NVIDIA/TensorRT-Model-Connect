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

## FP8 quantization study (not shipped)

FP8 was measured on the fp16 synthesis engine with TensorRT 11.5 on B200 and
B300 and is not shipped: it is not faster than fp16 and the waveform quality
drops far below the fp16 level.

Recipe: FP8 (e4m3) on dense (one-group) convolutions, with a static per-tensor
input scale (largest input over 16 calibration sentences through Transformers
FP32, divided by 448), an FP8 weight with one scale per output channel and an
fp16 Dequantize. The transposed upsampling convolutions, the last HiFi-GAN
convolution (one output channel) and the conditioning engine stay unquantized.
The plan inspector shows FP8 convolutions for every quantized layer. Quality on
the 12 held-out sentences with 2 seeds each from the Precision section, against
the FP32 engine with the same conditioning and noise:

| Variant | Convolutions | B200 ms at 256 / 1024 frames | B300 ms at 256 / 1024 frames | Plan MiB | SNR dB (mean / lowest) | Log-mel L1 |
|---|---|---|---|---|---|---|
| fp16 (default) | 0 | 1.05 / 2.18 | 1.02 / 2.10 | 44.5 | 38.1 / 27.5 | 0.11 |
| FP8 HiFi-GAN | 73 | 1.04 / 2.12 | 1.02 / 2.10 | 36.5 | 14.6 / 7.4 | 0.43 |
| FP8 HiFi-GAN, first two stages | 37 | 1.03 / 2.02 | - | 36.6 | 14.7 / 7.4 | 0.23 |
| FP8 flows | 40 | 1.05 / 2.13 | 1.03 / 2.09 | 38.2 | 2.7 / -2.0 | 0.30 |
| FP8 flows and HiFi-GAN | 113 | 1.01 / 2.08 | 0.99 / 2.03 | 30.2 | 2.7 / -1.9 | 0.51 |

Times are the synthesis engine alone (CUDA events). Dropping the 8 HiFi-GAN
convolutions whose input scale is more than 10 times the median of their kind
gives 15.9 / 8.3 dB. The flows are coupling layers that run in reverse, so an
error in one flow shifts the input of the next one and of HiFi-GAN. The
synthesis convolutions are narrow (32 to 512 channels), so FP8 saves at most 7% of the
synthesis time. NVFP4 was not tried: TensorRT does not support it on
convolutions, and FP8 already gives no gain.
