# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pocket TTS official MLX Audio reference for ``generate_audio`` (``text_to_speech``),
matching families/pocket_tts/tests/reference.py."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

SAMPLE_RATE = 24000
VOICE_FILE = "embeddings/alba.safetensors"


def _checkpoint_dir(spec: Any) -> Path:
    path = Path(spec.model)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=spec.model, revision=spec.revision))


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        import mlx.core as mx
        from mlx_audio.tts.utils import load

        self.spec, self.host = spec, host
        root = _checkpoint_dir(spec)
        mx.set_default_device(mx.cpu)
        self.model = load(root)
        self.model.temp = 0.0
        self.voice = mx.load(str(root / VOICE_FILE))["audio_prompt"]

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        text = str(self.host.required(request, "prompt"))

        def run() -> np.ndarray:
            import mlx.core as mx

            mx.set_default_device(mx.cpu)
            state = self.model.init_state()
            self.model._run_flow_lm_and_increment_step(
                model_state=state, audio_conditioning=self.voice
            )
            self.model._slice_flow_cache(state, self.voice.shape[1])
            samples = np.asarray(self.model.generate_audio(state, text), dtype=np.float32).reshape(
                -1
            )
            if samples.size == 0 or not np.isfinite(samples).all():
                raise self.host.Error("Pocket TTS MLX reference returned invalid speech samples")
            return samples

        samples, model_ms = self.host.timed(run)
        observation = self.host.tensor_observation(samples, artifact_base)
        seconds = int(samples.shape[-1]) / float(SAMPLE_RATE)
        return self.host.invocation(
            {**observation, "sample_rate": SAMPLE_RATE, "audio_seconds": seconds},
            model_ms,
            realtime_factor=seconds / (model_ms / 1000.0) if model_ms > 0 else None,
        )
