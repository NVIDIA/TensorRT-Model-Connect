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
