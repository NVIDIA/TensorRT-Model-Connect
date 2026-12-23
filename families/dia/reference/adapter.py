# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dia 1.6B official Transformers reference adapter with pinned Descript Audio Codec,
matching families/dia/tests/test_e2e.py."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

SAMPLE_RATE = 44100
DAC_REPO_ID = "descript/dac_44khz"
DAC_REVISION = "c1bc521685adf9cfe247bc39a5ca58917eda1ac4"


def _resolve_snapshot(repo_id: str, revision: str | None) -> Path:
    path = Path(repo_id)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        return Path(snapshot_download(repo_id=repo_id, revision=revision, local_files_only=True))
    except LocalEntryNotFoundError:
        return Path(snapshot_download(repo_id=repo_id, revision=revision))


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        import torch
        from transformers import (
            DacModel,
            DiaFeatureExtractor,
            DiaForConditionalGeneration,
            DiaProcessor,
            DiaTokenizer,
        )

        self.spec, self.host, self.torch = spec, host, torch
        root = _resolve_snapshot(spec.model, spec.revision)
        codec_dir = (
            root / "audio_tokenizer"
            if (root / "audio_tokenizer").is_dir()
            else _resolve_snapshot(DAC_REPO_ID, DAC_REVISION)
        )
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        codec = (
            DacModel.from_pretrained(codec_dir, dtype=torch.float32, trust_remote_code=False)
            .to(spec.device)
            .eval()
        )
        self.processor = DiaProcessor(
            DiaFeatureExtractor.from_pretrained(root),
            DiaTokenizer.from_pretrained(root),
            audio_tokenizer=codec,
        )
        self.model = (
            DiaForConditionalGeneration.from_pretrained(
                root,
                dtype=spec.dtype,
                attn_implementation="eager",
                trust_remote_code=False,
            )
            .to(spec.device)
            .eval()
        )

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        torch = self.torch
        text = str(self.host.required(request, "prompt"))
        max_new_tokens = int(request.get("max_new_tokens") or 128)
        inputs = self.processor(text=text, return_tensors="pt").to(self.spec.device)

        def run() -> np.ndarray:
            with torch.inference_mode():
                generated = self.model.generate(
                    **inputs,
                    use_cache=False,
                    do_sample=False,
                    guidance_scale=1.0,
                    temperature=1.0,
                    top_k=1,
                    top_p=1.0,
                    max_new_tokens=max_new_tokens,
                )
                audio = self.processor.batch_decode(generated)[0]
                return np.asarray(audio.float().cpu().numpy(), dtype=np.float32).reshape(-1)

        samples, model_ms = self.host.timed(run)
        observation = self.host.tensor_observation(samples, artifact_base)
        seconds = int(samples.shape[-1]) / float(SAMPLE_RATE)
        return self.host.invocation(
            {**observation, "sample_rate": SAMPLE_RATE, "audio_seconds": seconds},
            model_ms,
            realtime_factor=seconds / (model_ms / 1000.0) if model_ms > 0 else None,
        )
