# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Wav2Vec2-BERT's Transformers spectral encoder reference for ``encode_spectrogram``
(``spectrogram_to_frame_features``), matching families/wav2vec2_bert/tests/test_e2e.py."""

from pathlib import Path
from typing import Any, Mapping

import numpy as np


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import Wav2Vec2BertModel

        self.spec, self.host = spec, host
        self.model = host.maybe_compile(Wav2Vec2BertModel.from_pretrained(
            spec.model, **spec.model_kwargs(), attn_implementation="eager"
        ).to(spec.device, spec.dtype).eval(), spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        frames = int(self.host.required(request, "frames"))
        mel_bins = int(request.get("mel_bins", 160))
        raw = self.host.load_bytes(str(self.host.required(request, "spectrogram_path")))
        arr = np.frombuffer(raw, dtype="<f4").reshape(1, frames, mel_bins).copy()
        features = torch.from_numpy(arr).to(self.spec.device, self.spec.dtype)
        mask = torch.ones((1, frames), dtype=torch.long, device=self.spec.device)
        hidden, model_ms = self.host.timed(
            lambda: self.model(input_features=features, attention_mask=mask).last_hidden_state[0].float())
        arr_out = hidden.cpu().numpy()
        return self.host.invocation(self.host.deferred_values({
            "encoded_spectrograms": 1,
            "shape": list(arr_out.shape),
        }, {"values": arr_out}), model_ms)
