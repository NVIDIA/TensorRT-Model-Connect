# SpeechT5 HiFi-GAN vocoder

This family builds the `microsoft/speecht5_hifigan` vocoder as one fp32
TensorRT engine for `spectrogram_to_audio`: an 80-bin log-mel spectrogram (64
frames in the manifest, 1 to 1024 frames at build time), batch 1, to 16 kHz
audio (256 samples per frame). The graph has only convolutions, transposed
convolutions, leaky ReLU and sums; it has no linear layers. The family has no
quantized build.

## Quantization

FP8 and NVFP4 are not used, and no quantized engine was built or measured on
GPU for this family. All weights are in 78 convolutions (74 convolutions and 4
transposed convolutions, kernel 3 to 11 along time): about 12.7M parameters,
about 51 MB in fp32, which read in about 0.006 ms at about 8 TB/s. TensorRT
has no NVFP4 convolution (block-scaled FP4 needs a 2-D GEMM), so NVFP4 does
not apply. For FP8 the closest measured precedent is `timm_dpn`: with its 1x1
convolutions in FP8, the engine ran at 0.95x to 0.99x of fp16 (TensorRT 11.4)
and lost 2.2 to 3.0 top-1 points. FP8 convolutions on a 13M vocoder would give
no useful gain, and the E2E test requires a 60 dB SNR against the reference
waveform.
