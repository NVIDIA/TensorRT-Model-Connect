# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FastSpeech2 Conformer + HiFi-GAN official Transformers reference adapter,
matching families/fastspeech2_conformer/tests/test_e2e.py."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

SAMPLE_RATE = 22050
VOCODER_REPO_ID = "espnet/fastspeech2_conformer_hifigan"
VOCODER_REVISION = "70d3712097eca74aa6782a9f5d7e46203a0f7f04"


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        import torch
        from tensorrt_model_connect.model_support import resolve_model
        from transformers import (
            FastSpeech2ConformerHifiGan,
            FastSpeech2ConformerModel,
            FastSpeech2ConformerTokenizer,
        )

        self.spec, self.host, self.torch = spec, host, torch
        root = resolve_model(spec.model, spec.revision)
        vocoder_dir = (
            root / "vocoder"
            if (root / "vocoder").is_dir()
            else resolve_model(VOCODER_REPO_ID, VOCODER_REVISION)
        )
        torch.set_float32_matmul_precision("highest")
        self.tokenizer = FastSpeech2ConformerTokenizer.from_pretrained(root, local_files_only=True)
        self.model = (
            FastSpeech2ConformerModel.from_pretrained(root, dtype=spec.dtype, local_files_only=True)
            .to(spec.device)
            .eval()
        )
        self.vocoder = (
            FastSpeech2ConformerHifiGan.from_pretrained(
                vocoder_dir, dtype=spec.dtype, local_files_only=True
            )
            .to(spec.device)
            .eval()
        )

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        torch = self.torch
        text = str(self.host.required(request, "prompt"))
        ids = self.tokenizer(text, return_tensors="pt").input_ids.to(self.spec.device)

        def run() -> np.ndarray:
            with torch.inference_mode():
                spectrogram = self.model(ids, return_dict=True).spectrogram
                waveform = self.vocoder(spectrogram)
                return np.asarray(waveform.float().cpu().numpy(), dtype=np.float32).reshape(-1)

        samples, model_ms = self.host.timed(run)
        if samples.size == 0 or not np.isfinite(samples).all():
            raise self.host.Error("FastSpeech2 Conformer reference returned invalid audio samples")
        observation = self.host.tensor_observation(samples, artifact_base)
        seconds = int(samples.shape[-1]) / float(SAMPLE_RATE)
        return self.host.invocation(
            {**observation, "sample_rate": SAMPLE_RATE, "audio_seconds": seconds},
            model_ms,
            realtime_factor=seconds / (model_ms / 1000.0) if model_ms > 0 else None,
        )
