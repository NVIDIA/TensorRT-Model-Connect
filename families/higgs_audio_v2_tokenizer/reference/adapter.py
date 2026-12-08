# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Higgs Audio v2 Tokenizer's Transformers decoder reference for ``decode_audio_codes``
(``audio_codebook_tokens_to_audio``), matching families/higgs_audio_v2_tokenizer/tests/test_e2e.py."""

from pathlib import Path
from typing import Any, Mapping

import numpy as np

SAMPLE_RATE = 24000


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import HiggsAudioV2TokenizerModel

        self.spec, self.host = spec, host
        self.model = host.maybe_compile(HiggsAudioV2TokenizerModel.from_pretrained(
            spec.model, **spec.model_kwargs()
        ).to(spec.device, spec.dtype).eval(), spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        codebooks = int(self.host.required(request, "codebooks"))
        frames = int(self.host.required(request, "frames"))
        raw = self.host.load_bytes(str(self.host.required(request, "codes_path")))
        codes = np.frombuffer(raw, dtype="<i4").reshape(1, codebooks, frames).copy()
        tensor = torch.from_numpy(codes).to(device=self.spec.device, dtype=torch.long)
        audio, model_ms = self.host.timed(
            lambda: self.model.decode(tensor, return_dict=True).audio_values.float().reshape(-1))
        observation = self.host.tensor_observation(audio, artifact_base)
        seconds = int(audio.shape[-1]) / SAMPLE_RATE
        return self.host.invocation(
            {**observation, "sample_rate": SAMPLE_RATE, "audio_seconds": seconds},
            model_ms,
            realtime_factor=seconds / (model_ms / 1000.0) if model_ms > 0 else None,
        )
