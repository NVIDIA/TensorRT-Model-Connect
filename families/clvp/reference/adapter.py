# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CLVP official TorToiSe + UnivNet reference adapter for ``generate_audio`` (``text_to_speech``),
wrapping families/clvp/tests/reference.py."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

SAMPLE_RATE = 24000
TORTOISE_ID = "jbetker/tortoise-tts-v2"
TORTOISE_REVISION = "b20a372926b4d6132bcec0a7087f5dd14c8d9e10"


def _checkpoint_dir(spec: Any) -> Path:
    path = Path(spec.model)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=spec.model, revision=spec.revision))


def _auxiliary_dir(root: Path) -> Path:
    if (root / "diffusion_decoder.pth").is_file() and (root / "vocoder.pth").is_file():
        return root
    from huggingface_hub import hf_hub_download

    diffusion = Path(
        hf_hub_download(
            repo_id=TORTOISE_ID,
            revision=TORTOISE_REVISION,
            filename="diffusion_decoder.pth",
        )
    )
    hf_hub_download(
        repo_id=TORTOISE_ID,
        revision=TORTOISE_REVISION,
        filename="vocoder.pth",
    )
    return diffusion.parent


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from families.clvp.tests.reference import synthesize

        self.spec, self.host = spec, host
        self._synthesize = synthesize
        self.root = _checkpoint_dir(spec)
        self.aux_root = _auxiliary_dir(self.root)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        text = str(self.host.required(request, "prompt"))
        seed = max(int(request.get("seed", 0)), 0)

        def run() -> np.ndarray:
            torch.set_float32_matmul_precision("highest")
            torch.backends.cudnn.allow_tf32 = False
            waveform, _, _ = self._synthesize(
                self.root, text, seed, aux_root=self.aux_root, device=self.spec.device
            )
            return np.asarray(waveform, dtype=np.float32).reshape(-1)

        samples, model_ms = self.host.timed(run)
        observation = self.host.tensor_observation(samples, artifact_base)
        seconds = int(samples.shape[-1]) / float(SAMPLE_RATE)
        return self.host.invocation(
            {**observation, "sample_rate": SAMPLE_RATE, "audio_seconds": seconds},
            model_ms,
            realtime_factor=seconds / (model_ms / 1000.0) if model_ms > 0 else None,
        )
