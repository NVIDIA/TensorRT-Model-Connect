# LASR (CTC)

Speech transcription with Google LASR Conformer CTC (`LasrForCTC`), validated on
[`google/medasr`](https://huggingface.co/google/medasr) at revision
`ae1e4845b4b07479735d93e1e591e566435b7104`.

| | |
|---|---|
| Task | `speech_transcription` |
| Precision | `bf16` (default) or `fp32` (the checkpoint's stored dtype) |
| Input | 16 kHz float32 PCM; multi-channel clips are averaged to mono; other sample rates are rejected (no resampler) |
| Length | 2,320 samples (one CTC frame) up to `max_sequence_length` samples (default 960,000 = 60 s, bounded by 600 s and `max_position_embeddings`) |
| Decoding | greedy CTC: first maximum logit per frame, consecutive repeats collapsed, blank (`<epsilon>`, id 0) dropped, special tokens skipped, Metaspace decoded (`▁` -> `' '`, one leading space stripped) |

## Structure

- `encoder.plan` — single strongly typed TensorRT engine taking rank-1 FP32 `waveform` and returning rank-1
  int32 `frame_ids`:
  - Front end (`LasrFeatureExtractor`) in FP32: unpadded windowed real-DFT (`win_length=400`, `n_fft=512`,
    `hop_length=160`, symmetric Hann window), power spectrum, Kaldi-mel filterbank (125–7500 Hz, 128 bins, DC
    zeroed), `clamp(min=1e-5)` and natural log.
  - Subsampler (`LasrEncoderSubsampling`) in FP32: `dense_0` + ReLU, two stride-2 `Conv1d(k=5)` + ReLU layers,
    `dense_1`.
  - 17 Conformer blocks (`LasrEncoderBlock`): FP32 residual stream, bias-free LayerNorm (`eps=1e-6`),
    configurable FFN/conv residual weights (`[1.5, 0.5]` and `[2.0, 1.0]`), RoPE bidirectional multi-head
    self-attention (queries scaled by `head_dim ** -0.5` before dot product, FP32 scores/softmax/values),
    convolution module with FP32 GLU, asymmetric `padding="same"` depthwise `Conv1d(k=32)` (`pre=15, post=16`),
    folded `BatchNorm1d` (`eps=1e-5`), and SiLU.
  - Final bias-free LayerNorm, FP32 `ctc_head` and `first_argmax` (non-finite logits emit sentinel `vocab_size`,
    which the runtime rejects).
- `runtime/` — `trtmc_model_lasr`: strict bundle geometry/vocabulary validation, mono mixing, request contract
  enforcement, greedy CTC collapse and Metaspace decoding.

## Use

```bash
python -m tensorrt_model_connect build google/medasr \
  --revision ae1e4845b4b07479735d93e1e591e566435b7104 -o medasr.bundle
trtmc transcribe medasr.bundle --runtime-root /path/to/runtime --input test_audio.wav
```

Add `--precision fp32` for the FP32 engine that matches the official FP32 `LasrForCTC` token for token.

## Performance

`bf16` is the default since it is about 1.9x faster than `fp32` at the same accuracy. Encoder time per
request (`google/medasr`, TensorRT 11.5.0.63, batch 1, 200 LibriSpeech test-clean/test-other clips for the
error rates):

| GPU | Clip | `fp32` | `bf16` | Speedup |
|---|---|---|---|---|
| B200 | 10 s | 5.16 ms | 2.02 ms | 2.55x |
| B200 | 30 s | 8.11 ms | 3.81 ms | 2.13x |
| B200 | 60 s | 15.72 ms | 8.45 ms | 1.86x |
| B300 | 10 s | 4.95 ms | 1.90 ms | 2.61x |
| B300 | 30 s | 7.81 ms | 3.60 ms | 2.17x |
| B300 | 60 s | 15.19 ms | 8.09 ms | 1.88x |

| Metric (200 clips) | `fp32` | `bf16` |
|---|---|---|
| Engine size | 408 MB | 212 MB |
| Collapsed CTC tokens that differ from FP32 `LasrForCTC` (edit distance / tokens) | 0 | 0.12% to 0.15% |
| Clips identical to FP32 `LasrForCTC` | 200 | 190 to 191 |
| WER against the LibriSpeech transcripts (FP32 `LasrForCTC`: 21.05%) | 21.05% | 20.96% to 20.99% |

The WER is high because MedASR targets medical dictation, not read audiobooks; it is a relative check here.

## Tests

- CPU: `test_support.py`, `test_config.py`, `test_checkpoint.py`, `test_frontend.py`, `test_vocabulary.py`, and
  C++ unit tests `tests/cpp/test_runtime.cpp` and `tests/cpp/test_pipeline.cpp`.
- GPU: `test_graph.py` (front end, subsampler, Conformer blocks, precision regressions, full engine vs
  Transformers on synthetic checkpoints) and `test_e2e.py` (build, `trtmc transcribe`, C and C++ SDK consumers,
  contract checks, official FP32 `LasrForCTC` parity).

Test audio provenance and licenses: `ASSET_LICENSES.md`.
