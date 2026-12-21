# Moonshine Streaming

This family builds `moonshine-ai/moonshine-streaming-medium` for `speech_transcription`: an encoder engine
(waveform up to 24 s to encoder rows) and a decoder engine that re-runs the full 256-row decoder for every
generated token (greedy).

The default precision is fp16: the encoder and decoder layers run in fp16, while the waveform front end, the
attention (both products, the masks and the softmax), the layer-norm statistics, the encoder output, the
vocabulary projection and the engine I/O stay float32. `--precision fp32` builds every layer in float32 with
TF32 off.

## Quantization

`--quantization fp8` quantizes the original checkpoint at build time; FP8 weights are never stored. The query,
key, value and output projections of the encoder self-attention, the decoder self-attention and the decoder
cross-attention, and the two MLP projections of every encoder and decoder layer get per-tensor FP8 weights
(amax / 448, floor 2^-24) and static activation scales from `fp8_activation_scales.json`, calibrated with
ModelOpt `FP8_DEFAULT_CFG` (max) on 128 LibriSpeech `clean` validation clips transcribed with `generate`
(`calibrate_fp8_scales.py`). `model.encoder.layers.12.mlp.fc2` is an outlier (input scale above 20x the median
of its kind) and stays unquantized. The front end, the embeddings, the norms, the attention products and the
vocabulary projection are not quantized.

TensorRT 11.4, mean request time over 20 LibriSpeech clips (encoder plus greedy decode) and plans:

| Build | B200 | B300 | Plans |
|---|---|---|---|
| fp32 | 133.2 ms | 128.0 ms | 940 MiB |
| fp16 (default) | 66.5 ms (2.00x) | 63.4 ms (2.02x) | 543 MiB |
| fp16 + FP8 | 64.5 ms (2.06x) | 61.9 ms (2.07x) | 351 MiB |

Word error rate on LibriSpeech test clips of at most 24 s (B300: 200 `clean` and 200 `other`; B200: 100 and 100;
calibration used the validation split):

| Build | WER clean (B300 / B200) | WER other (B300 / B200) | Transcript equal to the float32 model |
|---|---|---|---|
| float32 PyTorch reference | 2.45 / 2.39 % | 5.83 / 5.65 % | - |
| fp16 (default) | 2.45 / 2.39 % | 5.81 / 5.60 % | 97 to 100 % |
| fp16 + FP8 | 2.58 / 2.61 % | 6.06 / 5.65 % | 85 to 90 % |

No build gives a non-finite logit on the test clips or on silence, loud noise, full-scale square waves and a
24 s noise clip.
