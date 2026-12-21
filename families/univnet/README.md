# UnivNet vocoder

This family builds the [dg845/univnet-dev](https://huggingface.co/dg845/univnet-dev)
c32 generator for the `spectrogram_to_audio` Task. Build precision is FP32 with
TensorRT on one device. The family accepts a single, contiguous, time-major
log-mel spectrogram with 100 bins. Match the checkpoint's
[feature extractor](https://huggingface.co/dg845/univnet-dev/blob/fbfdd9ac17e7708deb785156e18131e7aee10ee3/preprocessor_config.json)
using 24 kHz audio, a 256-sample hop, and no optional log-mel normalization. The
family returns 256 mono PCM samples at 24 kHz per input frame. Each bundle
accepts the exact frame count it was built for, between 4 and 1,024 inclusive.

```bash
python -m tensorrt_model_connect build dg845/univnet-dev \
  --revision fbfdd9ac17e7708deb785156e18131e7aee10ee3 \
  --max-sequence-length 256 --output univnet.bundle
trtmc univnet vocode univnet.bundle log-mel.npy --runtime-root /path/to/lib \
  --output output.wav --seed 913
```

Save the input with `numpy.save` as a C-order, little-endian float32 array of
shape `[frames, 100]`. Output is a float32 WAV. The optional `seed` Task setting
takes an unsigned 32-bit integer. Omitting it generates fresh Gaussian noise.
A seed reproduces the family's noise stream.

The validation fixture's origin is listed in [ASSET_LICENSES.md](../../ASSET_LICENSES.md).

## Quantization

FP8 and NVFP4 are not used, and no quantized engine was built or measured on
GPU for this family. The family builds FP32 only.

- The c32 generator has 14.8M weights (about 59 MB in FP32); 4.7M of them are
  the kernel predictor's output convolution (64 to 24,576 channels, kernel 3),
  which runs at the mel frame rate.
- For 256 frames the engine does about 7 GMAC: 3.6 GMAC in that kernel
  predictor convolution (a GEMM with 256 rows), about 2 GMAC in the
  location-variable convolutions (one small matrix product per frame with
  K = 96 and N = 64) and about 1.3 GMAC in 32-channel convolutions at the
  audio sample rate (up to 65,536 samples). The sample-rate part is bound by
  memory traffic of the 32-channel activations, not by math.
- The one large GEMM computes the convolution kernels and biases that are
  then applied directly to the waveform, so its errors go straight into the
  audio; FP8 there would need its own quality study for a small share of the
  engine time.
- NVFP4: TensorRT has no FP4 convolution, and the per-frame location-variable
  products are too small for 4-bit GEMMs.
