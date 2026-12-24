# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pocket TTS official MLX Audio reference for ``generate_audio`` (``text_to_speech``),
pinned to a single worker thread so MLX's thread-local CPU stream stays consistent."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Mapping

import numpy as np

SAMPLE_RATE = 24000
VOICE_FILE = "embeddings/alba.safetensors"


def _checkpoint_dir(spec: Any) -> Path:
    from tensorrt_model_connect.model_support import resolve_model

    return resolve_model(spec.model, spec.revision)


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        self.spec, self.host = spec, host
        root = _checkpoint_dir(spec)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pocket-tts-mlx")

        def _load() -> tuple[Any, Any]:
            import mlx.core as mx
            from mlx_audio.tts.utils import load

            mx.set_default_device(mx.cpu)
            model = load(root)
            model.temp = 0.0
            voice = mx.load(str(root / VOICE_FILE))["audio_prompt"]
            if hasattr(mx, "eval"):
                mx.eval(voice)
            return model, voice

        self.model, self.voice = self._executor.submit(_load).result()

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        text = str(self.host.required(request, "prompt"))

        def _run_on_mlx_thread() -> np.ndarray:
            import mlx.core as mx

            mx.set_default_device(mx.cpu)
            state = self.model.init_state()
            self.model._run_flow_lm_and_increment_step(
                model_state=state, audio_conditioning=self.voice
            )
            self.model._slice_flow_cache(state, self.voice.shape[1])
            audio = self.model.generate_audio(state, text)
            if hasattr(mx, "eval"):
                mx.eval(audio)
            samples = np.asarray(audio, dtype=np.float32).reshape(-1)
            if samples.size == 0 or not np.isfinite(samples).all():
                raise self.host.Error("Pocket TTS MLX reference returned invalid speech samples")
            return samples

        samples, model_ms = self.host.timed(
            lambda: self._executor.submit(_run_on_mlx_thread).result()
        )
        observation = self.host.tensor_observation(samples, artifact_base)
        seconds = int(samples.shape[-1]) / float(SAMPLE_RATE)
        return self.host.invocation(
            {**observation, "sample_rate": SAMPLE_RATE, "audio_seconds": seconds},
            model_ms,
            realtime_factor=seconds / (model_ms / 1000.0) if model_ms > 0 else None,
        )
