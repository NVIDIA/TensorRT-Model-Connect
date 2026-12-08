# X-Codec HuBERT General

The native FP32 `audio_codec` profile targets [hf-audio/xcodec-hubert-general](https://huggingface.co/hf-audio/xcodec-hubert-general)
at `240735a1ade315cb9b22604fe898e7df03d67378`.
It accepts 1 to 65,536 normalized mono PCM samples at 16 kHz and uses all eight
codebooks (4 kbps). Encoding right-pads to a complete 320-sample frame.
Decoding trims the result to the original audio length carried in the tokens.

The encoder averages all HuBERT hidden states, combines semantic and DAC
acoustic features, and performs Euclidean residual vector quantization.
The decoder sums codebook embeddings and reconstructs the waveform with the
X-Codec variant of the DAC decoder. TensorRT runs both plans in FP32 with
TF32 disabled, including normalization and quantizer reductions.

The `IAudioCodec` Task returns integer codebook indices and an opaque bundle
identity. Copies of a bundle retain that identity. A separate build produces a
new identity, so tokens must be encoded again after rebuilding.

```sh
trtmc encode-audio xcodec.bundle --input input.wav --output codes.json
trtmc decode-audio xcodec.bundle --input codes.json --output decoded.wav
```

The checkpoint E2E compares token indices and waveforms to Transformers. It
uses a speech recording (see `ASSET_LICENSES.md`), a chirp and a short tone.
