# Pocket TTS

This family builds the [Pocket TTS MLX checkpoint](https://huggingface.co/mlx-community/pocket-tts) for TensorRT. The public `text_to_speech` Task accepts a short English prompt and produces mono PCM at 24 kHz using the bundled Alba voice.

The builder expands the checkpoint's BF16 constants and builds strongly typed FlowLM, flow sampling and Mimi decoder plans. The runtime uses the English SentencePiece tokenizer from the pinned Kyutai snapshot. Each request accepts up to 50 text pieces subject to the bundle's sequence and audio limits. The task accepts `temperature` (0.7 by default) and `seed` (0 by default). Use `temperature=0` for deterministic comparisons. The family supports batch one with the `trt` backend.

The E2E tests compare native PCM with MLX Audio using the same checkpoint, prompt, voice and zero-temperature settings.

## Precision

| `--precision` | FlowLM transformer, Mimi decoder | Flow sampling network, engine I/O |
|---|---|---|
| `fp16` (default) | float16 | float32 |
| `fp32` | float32 (TF32 off) | float32 |

The flow sampling network runs one row per frame and is not faster in fp16, so it stays float32.

TensorRT 11.5, `--max-sequence-length 256`, 12 held-out English prompts (19 to 63 frames), zero temperature, sum of the median request times:

| | B200 FP32 | B200 fp16 | B300 FP32 | B300 fp16 |
|---|---|---|---|---|
| 12 requests | 860 ms | 320 ms | 844 ms | 600 ms |

The FP32 build at the default sequence length (1024) fails on B200 and B300 with TensorRT 11.5: the Mimi decoder plan does not build (on B300: no tactic inside the 1 GiB workspace). The fp16 build at 1024 builds and runs at the same speed.

fp16 changes each autoregressive step by a relative 0.21% on B200 and 0.44% on B300 (FlowLM condition, median over 509 teacher-forced steps; FP32: 2e-6), so the speech drifts in phase and timing from MLX Audio while saying the same words. On held-out prompts, Whisper small.en gives the same transcripts as for MLX Audio (32 prompts), the mean log-mel distance along a DTW alignment is 0.81 dB (20 prompts; FP32: 0.001 dB), and 31 of 32 prompts have the same frame count (the other differs by one frame). Bundles (256 sequence length) shrink from 386 to 223 MiB. The FP32 E2E cases still compare waveforms at relative L2 0.005; the fp16 cases bound the mean log-mel distance at 2 dB and the frame difference at 2 frames.
