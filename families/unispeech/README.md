# UniSpeech Large frame features

The UniSpeech family builds the speech encoder of
[microsoft/unispeech-large-1500h-cv](https://huggingface.co/microsoft/unispeech-large-1500h-cv/tree/4e1a2ace9d4d4ef4bafd208826ef02af0336ad7e)
as a single-GPU TensorRT bundle (fp16 by default) for the existing `audio_features` Task.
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

## Precision

The default build is fp16; `--precision fp32` builds the previous float32 engine
(TF32 off). In fp16 the convolutions, projections and attention run in fp16; every
layer norm takes its statistics and affine term in float32. The engine still reads
the float32 waveform and writes float32 frames, so the runtime and the bundle
format do not change.

TensorRT 11.5, request time (waveform upload, engine, frame download), median of 7
rounds of 20 requests on LibriSpeech speech, B200 / B300:

| Clip | fp32 | fp16 (default) | Speedup |
|---|---|---|---|
| 0.5 s | 4.18 / 4.06 ms | 0.87 / 0.93 ms | 4.8x / 4.3x |
| 1 s | 4.23 / 4.09 ms | 0.87 / 0.93 ms | 4.9x / 4.4x |
| 2 s | 4.95 / 4.77 ms | 0.92 / 1.01 ms | 5.4x / 4.7x |

The plan is 1207 MiB in fp32 and 605 / 608 MiB in fp16.

Quality against the Transformers fp32 encoder on 798 windows from 399 LibriSpeech
test clips (the first 2 s and about 1 s from the middle of each clip): the mean
per-frame cosine similarity is 0.99999 and the mean relative error 0.3% to 0.4%.
The checkpoint's phoneme CTC projection (`ctc_proj`, not part of the bundle) gives
the same argmax phoneme on 99.9% / 99.86% of frames, with a mean KL of 1.2e-5 /
2.7e-5 against the fp32 frames. No fp16 frame is non-finite on the test windows or on silence, white
noise, clipped loud speech, a square wave and the shortest accepted input.

The fp16 premerge case bounds the relative error of the two speech inputs at 0.02
and their mean per-frame cosine similarity at 0.999 (measured 0.002 and 0.999997),
and the relative error of the silent input at 0.3 (measured 0.05 to 0.06).
