# Pocket TTS

This family builds the [Pocket TTS MLX checkpoint](https://huggingface.co/mlx-community/pocket-tts) for TensorRT. The public `text_to_speech` Task accepts a short English prompt and produces mono PCM at 24 kHz using the bundled Alba voice.

The builder expands the checkpoint's BF16 constants to FP32 and builds strongly typed FlowLM, flow sampling and Mimi decoder plans. The runtime uses the English SentencePiece tokenizer from the pinned Kyutai snapshot. Each request accepts up to 50 text pieces subject to the bundle's sequence and audio limits. The task accepts `temperature` (0.7 by default) and `seed` (0 by default). Use `temperature=0` for deterministic comparisons. The family supports batch-one FP32 with the `trt` backend.

The E2E tests compare native PCM with MLX Audio using the same checkpoint, prompt, voice and zero-temperature settings.
