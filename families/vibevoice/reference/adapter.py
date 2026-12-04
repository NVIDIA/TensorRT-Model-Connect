# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""VibeVoice's official Transformers reference for ``generate_audio`` (``text_to_speech``),
matching families/vibevoice/tests/test_e2e.py."""

from pathlib import Path
from typing import Any, Mapping

SAMPLE_RATE = 24000
TOKENIZER_REPO = "Qwen/Qwen2.5-1.5B"
TOKENIZER_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"


def _snapshot(repo_id: str, revision: str | None) -> Path:
    path = Path(repo_id)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=repo_id, revision=revision))


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from families.vibevoice.tests import reference

        self.spec, self.host = spec, host
        model_dir = _snapshot(spec.model, spec.revision)
        tokenizer_dir = _snapshot(
            str(spec.options.get("tokenizer_repo") or TOKENIZER_REPO),
            spec.options.get("tokenizer_revision", TOKENIZER_REVISION),
        )
        self.model = reference.load_reference(model_dir, spec.dtype, spec.device)
        self.processor = reference.reference_processor(tokenizer_dir, 3200)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        text = str(self.host.required(request, "prompt"))
        conversation = [{"role": "0", "content": [{"type": "text", "text": text}]}]
        inputs = self.processor.apply_chat_template(
            conversation,
            tokenize=True,
            return_dict=True,
            add_generation_prompt=True,
            return_tensors="pt",
            processor_kwargs={"sampling_rate": SAMPLE_RATE},
        ).to(self.spec.device)
        if "input_values" in inputs:
            inputs["input_values"] = inputs["input_values"].to(self.spec.dtype)
        gen_kwargs: dict[str, Any] = {}
        if int(request.get("max_new_tokens") or 0) > 0:
            gen_kwargs["max_new_tokens"] = int(request["max_new_tokens"])

        def run() -> Any:
            torch.manual_seed(max(int(request.get("seed", 0)), 0))
            audio = self.model.generate(**inputs, **gen_kwargs)
            return audio[0].float().reshape(-1)

        pcm, model_ms = self.host.timed(run)
        observation = self.host.tensor_observation(pcm, artifact_base)
        seconds = int(pcm.shape[-1]) / SAMPLE_RATE
        return self.host.invocation(
            {**observation, "sample_rate": SAMPLE_RATE, "audio_seconds": seconds},
            model_ms,
            realtime_factor=seconds / (model_ms / 1000.0) if model_ms > 0 else None,
        )
