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

## FP8 quantization study (not shipped)

FP8 was measured on top of the fp16 default with TensorRT 11.5 and is not shipped: it changes the speech about four times more than fp16 does, for a 1.18x faster request on B300 and a 0.94x (slower) request on B200.

Recipe (no published FP8 or NVFP4 checkpoint exists for Pocket TTS): W8A8 FP8 on the 24 FlowLM transformer projections (`in_proj`, `out_proj`, `linear1`, `linear2` of the 6 layers), per-tensor weight scale `amax / 448` from the BF16 weights, static per-tensor activation scale from max calibration of the PyTorch model over 32 English prompts (all autoregressive steps), Q/DQ in front of each GEMM. The flow sampling network (one row per frame) and the Mimi decoder stay unquantized (FP8 on the two Mimi transformer layers gave no speedup). The plan has real FP8 GEMMs; the FlowLM plan shrinks from 146 to 74 MiB.

TensorRT 11.5, `--max-sequence-length 256`, 12 held-out prompts, sum of the median request times:

| | B200 fp16 | B200 FP8 | B300 fp16 | B300 FP8 |
|---|---|---|---|---|
| 12 requests | 330 ms | 352 ms | 595 ms | 506 ms |

Quality against MLX Audio (held-out prompts):

| Check | fp16 | FP8 |
|---|---|---|
| FlowLM condition error per step, teacher-forced (median, 509 steps) | 0.21% (B200), 0.44% (B300) | 8.7% |
| Mean log-mel distance along a DTW alignment (20 prompts) | 0.81 dB | 3.3 dB |
| Prompts with a different frame count (20 prompts) | 1 | 9 |
| Whisper small.en transcripts | same as MLX Audio | same as MLX Audio |

A PyTorch simulation of the same FP8 rounding gives the same 8.7% step error, so the loss comes from the 8-bit activations, not from TensorRT. Each projection kind alone already costs 2.5% (`in_proj`) to 6.8% (`linear2`); per-output-channel weight scales do not help (8.65% in the simulation). The FlowLM reruns the full sequence for every frame, and most of its time is outside the GEMMs, which limits the speedup.
