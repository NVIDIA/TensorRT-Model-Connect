# UniSpeech Large frame features

The UniSpeech family builds the speech encoder of
[microsoft/unispeech-large-1500h-cv](https://huggingface.co/microsoft/unispeech-large-1500h-cv/tree/4e1a2ace9d4d4ef4bafd208826ef02af0336ad7e)
as a single-GPU FP32 TensorRT bundle for the existing `audio_features` Task.
It returns the final contextual encoder frames for one mono 16 kHz waveform
with 400 to 32,000 samples. Each frame contains 1024 values, with a hop of
320 input samples. The runtime applies the checkpoint's waveform normalization.

```bash
python -m tensorrt_model_connect build microsoft/unispeech-large-1500h-cv \
  --revision 4e1a2ace9d4d4ef4bafd208826ef02af0336ad7e -o unispeech-large-1500h-cv.bundle
trtmc extract-audio-features unispeech-large-1500h-cv.bundle --input speech.wav
```

The checkpoint test compares the native encoder with the pinned Transformers
reference on LibriSpeech clips of two lengths and the shortest supported
silent input. See [ASSET_LICENSES.md](../../ASSET_LICENSES.md) for the speech
fixture's provenance.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/unispeech/tests --e2e-testcase unispeech-large-1500h-cv -q
```

Set `TRTMC_BINARY` and `TRTMC_RUNTIME_ROOT` to your native build and
`TRTMC_UNISPEECH_MODEL_DIR` to the pinned checkpoint if it is stored outside
the local Hugging Face cache.
