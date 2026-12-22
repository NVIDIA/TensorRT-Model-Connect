# FastSpeech2-Conformer

`espnet/fastspeech2_conformer` implements `text_to_speech` with the publisher-recommended companion `espnet/fastspeech2_conformer_hifigan`, revision `70d3712097eca74aa6782a9f5d7e46203a0f7f04`. Provision that checkpoint under `CHECKPOINT/vocoder`. The native path includes English dictionary phonemization, all acoustic and variance-prediction layers, predicted-duration expansion, the spectrogram decoder/postnet, and the complete HiFi-GAN vocoder. Output is mono PCM at 22050 Hz. The companion's `normalize_before=false` leaves its absent mean/scale buffers unused.

The initial profile accepts one English utterance on one GPU, up to 128 phoneme IDs including EOS and 4096 predicted mel frames. Omitted language means English; explicit language is `en`. The native frontend accepts ASCII CMU dictionary words, internal apostrophes, whitespace, and single `,.?!` punctuation followed by whitespace or end of input. Words requiring part-of-speech-dependent pronunciation and words outside the provisioned dictionary are rejected. Numbers, abbreviations containing periods, symbol expansion, and neural pronunciation prediction are outside this initial profile. Runtime never imports Python or invokes an external phonemizer.

Install `requirements.txt` and provision NLTK `cmudict`, `averaged_perceptron_tagger`, and `averaged_perceptron_tagger_eng` before building. The builder reads the official g2p-en dictionary and excludes its homographs; its accepted vocabulary is retained in the bundle. The validation corpus data was pinned to `nltk/nltk_data` revision `550b6625bcef1f2abff2ff770a5a0d272c9c6b2a`. CMU dictionary licensing and attribution remain available in the provisioned corpus.

Build with `trtmc build CHECKPOINT --family fastspeech2_conformer --task text_to_speech --output model.bundle` (fp16, the default) or add `--precision fp32`. Select `pytest families/fastspeech2_conformer/tests --e2e-model fastspeech2_conformer` with `TRTMC_FASTSPEECH2_CONFORMER_MODEL_DIR`, `TRTMC_NATIVE_BUILD_DIR`, `TRTMC_RUNTIME_ROOT`, and `NLTK_DATA` set. Two full public-SDK waveform comparisons use the original Transformers tokenizer, complete acoustic model and pinned companion vocoder independently. Unit checks cover pronunciation, duration expansion and invalid profile handling.

Run the native pronunciation and duration-expansion checks from a CMake build
configured with `TRTMC_BUILD_TESTS=ON`.

```sh
cmake --build build --target test_fastspeech2_conformer_math
ctest --test-dir build -R '^fastspeech2_conformer_math$' --output-on-failure
```

## Precision

fp16 is the default. The spectrogram decoder with its postnet and the HiFi-GAN vocoder
build in fp16 (fp16 weights and compute, layer norms in fp32); the acoustic model
(encoder, duration, pitch and energy predictors) stays fp32 in both precisions, so the
predicted durations and the frame count are those of the fp32 model. Every engine still
reads and writes fp32, so the runtime and the bundle format are unchanged.
`--precision fp32` builds the previous fp32 engines (TF32 off).

TensorRT 11.5, one utterance, full request as the runtime runs it (acoustic engine, host
duration expansion, decoder, vocoder, host copies between them), median of 7 interleaved
rounds; B200 / B300:

| Text (phoneme IDs, mel frames) | fp32 (ms) | fp16 (ms) | Speedup |
|---|---|---|---|
| "Hello, my dog is cute." (18, 150) | 9.78 / 9.61 | 4.25 / 4.34 | 2.30x / 2.21x |
| LibriSpeech sentence (59, 407) | 13.50 / 13.28 | 4.78 / 4.97 | 2.82x / 2.67x |
| LibriSpeech sentence (125, 980) | 24.29 / 23.87 | 5.78 / 6.05 | 4.20x / 3.95x |

At the 4096-frame limit the vocoder takes 63.9 / 61.9 ms in fp32 and 6.1 / 5.9 ms in
fp16, the decoder 26.5 / 25.8 ms and 5.8 / 5.6 ms. The bundle shrinks from 366 to
269 MiB. In fp16 the short request is led by the fp32 acoustic engine (about 2.5 ms).

Quality against the PyTorch fp32 model on 100 LibriSpeech test sentences (B200 / B300):
same length for every waveform; waveform SNR median 33.6 / 33.8 dB (minimum 24.2 /
24.4 dB, fp32 engine 84 dB); log-mel L1 distance 0.046 (fp32 engine 0.000); word error
rate of a wav2vec2-base-960h transcript of the speech 5.89% against 6.01% for the
PyTorch speech; no non-finite sample. The fp16 premerge cases
(`fastspeech2-conformer-fp16`) bound the waveform error per sample (0.1), its mean
(0.003) and the SNR (25 dB); the two E2E sentences measure 32.7 to 35.3 dB, at most
0.025 per sample and 0.0007 on average. The fp32 cases keep their bounds.

## FP8 quantization study (not shipped)

`--quantization fp8` is not offered. No FP8 or NVFP4 checkpoint of this model exists. A
self-quantized FP8 vocoder was measured on top of the fp16 build: the dense residual-block
convolutions of HiFi-GAN (kernels 3, 7, 11; the only large compute: 256 to 32 channels at
8x to 256x the frame rate) got static per-tensor input scales (`max(abs(input)) / 448`
over 64 LibriSpeech sentences through the PyTorch fp32 model) and per-tensor weight
scales (`max(abs(weight)) / 448`), as Quantize / Dequantize(fp16) around TensorRT
convolutions. The plan uses FP8 implicit-GEMM convolution kernels
(`e4m3` `fprop`). Two layer sets: all 72 residual-block convolutions, and only the 36 of
the 256- and 128-channel stages. The acoustic model and decoder stayed as in the fp16
build.

TensorRT 11.5, B200 / B300, same request measurement as above:

| Item | fp16 | FP8, 256/128-channel stages | FP8, all 72 |
|---|---|---|---|
| Request, 150 frames (ms) | 4.25 / 4.34 | 4.23 / 4.39 | 4.25 / 4.40 |
| Request, 407 frames (ms) | 4.78 / 4.97 | 4.74 / 4.94 | 4.78 / 4.97 |
| Request, 980 frames (ms) | 5.78 / 6.05 | 5.68 / 5.93 | 5.77 / 6.02 |
| Vocoder, 4096 frames (ms) | 6.06 / 5.89 | 5.48 / 5.29 | 5.67 / 5.47 |
| Vocoder plan (MiB) | 42.0 / 42.1 | 34.8 / 34.8 | 34.5 / 34.4 |
| Waveform SNR vs PyTorch fp32, median (dB) | 33.6 / 33.8 | 15.9 / 15.8 | 14.4 / 14.3 |
| Log-mel L1 vs PyTorch fp32 | 0.046 | 0.170 | 0.733 |
| ASR word error rate of the speech (PyTorch fp32: 6.01%) | 5.89% | 6.06% | 6.12% / 6.18% |

Not shipped: FP8 runs at 0.99x to 1.02x of the fp16 request (the vocoder alone 1.07x to
1.11x at the 4096-frame limit), the bundle shrinks by 7 MiB of 269 (3%), and the
spectral error against the original model grows 3.7x (16x with all convolutions) while
fp16 already gives 2.2x to 4.2x over the old fp32 default. No non-finite sample; under-scaled
input scales (x0.3) drop the SNR to 0.4 dB and raise the log-mel L1 to 2.48, so an
E2E bound on the waveform would catch a broken build.
