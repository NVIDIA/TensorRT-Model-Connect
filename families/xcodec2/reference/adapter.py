# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""XCodec2 Transformers reference adapter for ``decode_audio_codes`` (``audio_codebook_tokens_to_audio``)."""

from pathlib import Path
from typing import Any, Mapping

import numpy as np

REFERENCE_REPO = "HKUSTAudio/xcodec2-hf"
REFERENCE_REVISION = "64bd034d12d441299cdd535b15c33efd6ccdf252"
SAMPLE_RATE = 16000


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import Xcodec2Model

        self.spec, self.host = spec, host
        repo = spec.options.get("reference_model") or REFERENCE_REPO
        rev = spec.options.get("reference_revision") or REFERENCE_REVISION
        kwargs = {**spec.model_kwargs(), "revision": rev, "attn_implementation": "eager"}
        raw = Xcodec2Model.from_pretrained(repo, **kwargs, device_map=spec.device_map).eval()
        self.model = host.maybe_compile(raw, spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        codes_path = str(self.host.required(request, "codes_path"))
        frames = int(self.host.required(request, "frames"))
        raw = np.frombuffer(self.host.load_bytes(codes_path), dtype="<i4").copy()
        if raw.size != frames:
            raise self.host.Error(f"xcodec2 codes hold {raw.size} ints; expected {frames}")
        codes = torch.from_numpy(raw.reshape(1, 1, frames).astype(np.int64)).to(self.spec.device)

        def _decode():
            with torch.backends.mkldnn.flags(enabled=False):
                return self.model.decode(codes).audio_values.reshape(-1).float()

        audio, model_ms = self.host.timed(_decode)
        obs = self.host.tensor_observation(audio, artifact_base)
        seconds = int(audio.shape[-1]) / float(SAMPLE_RATE)
        return self.host.invocation({**obs, "sample_rate": SAMPLE_RATE, "audio_seconds": seconds}, model_ms)
