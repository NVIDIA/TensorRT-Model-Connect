# VibeVoice Acoustic Tokenizer

This family serves the `audio_to_audio` Task for
[microsoft/VibeVoice-AcousticTokenizer](https://huggingface.co/microsoft/VibeVoice-AcousticTokenizer).
Use the C or C++ Task SDK with one mono clip of 1–224,000 samples at 24 kHz.
The result owns reconstructed PCM at the same rate and length as the input.

The family normalizes the input, pads it to the 3,200-sample hop, and crops the
decoded waveform to the original length. Separate TensorRT encoder and decoder
plans pass the deterministic means internally and reconstruct in FP32 from the
checkpoint weights. Normalization, reductions and residual updates use FP32
or wider arithmetic. The manifest pins the checkpoint revision and the E2E
compares it against Transformers. See [ASSET_LICENSES.md](../../ASSET_LICENSES.md)
for the owned test audio.
