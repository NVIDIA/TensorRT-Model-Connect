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
