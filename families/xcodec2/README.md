# X-Codec2 speech token decoding

The TensorRT family implements the `audio_codebook_tokens_to_audio`
Task for the original [HKUSTAudio/xcodec2](https://huggingface.co/HKUSTAudio/xcodec2)
Vocos checkpoint. It reads the original safetensors decoder tensors,
projects the single finite scalar quantization codebook, runs the
convolutional and noncausal transformer decoder, and reconstructs the
waveform with window-normalized overlap-add.

The input is one codebook with integer IDs from 0 through 65535. Build with
`max_sequence_length` set to the desired number of codec frames, from 1
to 256. That bundle consumes exactly that count and returns 320 mono
float32 samples per frame at 16 kHz. The default is 256 frames. The
qualified path accepts codec tokens from a caller-provided encoder.

The pinned E2E uses the upstream speech fixture and the authors'
[Transformers conversion](https://huggingface.co/HKUSTAudio/xcodec2-hf) to
encode two input gains and compare native PCM. The qualification checks
peak error, SNR, shape, sample rate, and rejection of invalid codes and
profiles. The checkpoint is distributed under CC BY-NC 4.0.

## Precision

The default build (`--precision fp16`) runs the input convolution, the
residual convolution blocks and the 12 transformer blocks in fp16. The group,
RMS and final layer norms compute their statistics in FP32, and the codebook
projection, the spectral head and the inverse transform stay FP32, so the
engine keeps its int32 codes input and FP32 waveform output and the native
runtime is unchanged. `--precision fp32` builds the previous FP32 engine
(TF32 off).

Measured with TensorRT 11.5 at the default 256 frames (GPU time of one
request, CUDA events). Quality is measured on 79 held-out speech segments
of 5.12 s (LibriSpeech dummy split and the upstream fixture at two gains),
encoded with the Transformers conversion, against the PyTorch FP32 decoder.
The fp16 ranges cover two builds on each GPU:

| Build | B200 ms | B300 ms | Plan MiB | SNR dB (mean / lowest) | Log-mel L1 | Transcript change |
|---|---|---|---|---|---|---|
| FP32 | 4.06 | 3.93 | 722.5 | 108.8 / 78.6 | 0.0000 | 0.0% |
| fp16 (default) | 0.72 to 0.74 | 0.70 | 373.0 | 45.1 to 49.7 / 17.7 to 27.7 | 0.0019 to 0.0038 | 0.0% to 1.1% |
| PyTorch fp16, same graph | - | - | - | 50.3 / 25.5 | 0.0017 | 0.0% |

The fp16 build is 5.5x to 5.6x faster than FP32 on both GPUs, and its error
is close to the same graph run in PyTorch fp16. The log-mel L1 (natural log,
80 mel bands) is small next to the codec's own reconstruction error against
the original speech (0.70). Transcript change is the word error rate of
Whisper base.en transcripts of the decoded audio against those of the FP32
decode.

The fp16 E2E case (`xcodec2-fp16-official-speech-decode`) compares the fp16
engine with the Transformers FP32 decode of the upstream fixture at two
gains (measured 43.5 to 48.4 dB SNR, peak error 0.001 to 0.005; bounds 20 dB
and 0.05).

## FP8 quantization study (not shipped)

FP8 (e4m3) was measured on the fp16 default build with TensorRT 11.5 and is
not shipped: it gives no speedup on B200 or B300 and the decoded waveform
moves far more than with fp16. Recipe: FP8 Quantize/Dequantize on the input
and the weight of the transformer projections (fp16 Dequantize), a static
per-tensor activation scale (largest input over calibration codes, divided
by 448, computed at build time) and a per-tensor weight scale computed from
the original weights. Calibration on six seeded random code sequences and
on 16 encoded LibriSpeech segments gave about the same quality. The convolutions,
norms, codebook projection, spectral head and inverse transform stay as in
the fp16 build. The plan inspector shows one GEMM with FP8 inputs per
quantized projection (12, 24 and 48 for the q/k/v, feed-forward and all-four
variants). Same 79 held-out segments and metrics as the precision table
(GPU time measured in one job per GPU against the fp16 build):

| Quantized projections | B200 ms | B300 ms | Plan MiB | SNR dB (mean / lowest) | Log-mel L1 | Transcript change |
|---|---|---|---|---|---|---|
| none (fp16 default) | 0.72 | 0.70 | 373.0 | 45.1 to 49.7 / 17.7 to 27.7 | 0.0019 to 0.0038 | 0.0% to 1.1% |
| q/k/v | 0.72 | 0.69 | 337.3 | 29.7 to 30.2 / 17.7 to 17.9 | 0.021 | 0.5% to 0.7% |
| feed-forward (both GEMMs) | 0.72 | 0.71 | 278 | 22.3 to 22.7 / 13.0 | 0.056 | 1.9% to 2.6% |
| q/k/v and feed-forward | 0.72 | 0.67 | 241.8 | 22.2 to 22.3 / 11.4 to 12.3 | 0.060 | 3.5% to 3.9% |
| all four, with the attention output | 0.71 | 0.68 | 231 | 22.2 / 11.6 | 0.062 | 3.9% |
| feed-forward without blocks 10 and 11 | 0.71 | - | 293.4 | 25.1 / 13.0 | 0.044 | 1.8% |
| feed-forward without blocks 0 and 11 | 0.71 | - | 293.4 | 24.0 / 13.6 | 0.049 | 1.4% |

No variant produced non-finite audio. The decoder is about 0.7 ms per
request at batch 1 and its GEMMs have only 256 rows, so FP8 runs at 0.99x to
1.04x of the fp16 time. The spectral head predicts the phase of every STFT
bin from the last hidden state, so small hidden-state errors change the
waveform: every FP8 variant lowers the mean SNR from 45 to 50 dB to 22 to
30 dB and raises the log-mel error 5x to 30x over fp16. The gain would be
the smaller plan only, at a quality loss that is not small for a codec
decoder. NVFP4 was not tried because FP8 is not shipped.
