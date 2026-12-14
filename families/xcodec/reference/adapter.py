# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""X-Codec HuBERT General Transformers round-trip codec reference for ``codec_audio`` (``audio_codec``)."""

from __future__ import annotations

import json
from pathlib import Path
import threading
from typing import Any, Mapping

from families.xcodec.profile import CODEBOOKS, HOP, MAX_SAMPLES, SAMPLE_RATE

_TF32_LOCK = threading.Lock()


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from huggingface_hub import constants, snapshot_download
        from transformers import AutoFeatureExtractor, HubertConfig, XcodecConfig, XcodecModel

        self.spec, self.host = spec, host
        root = Path(
            snapshot_download(
                spec.model, revision=spec.revision, local_files_only=constants.HF_HUB_OFFLINE
            )
        )
        config_values = json.loads((root / "config.json").read_text(encoding="utf-8"))
        # Transformers 5.2 follows _name_or_path before reading embedded HuBERT fields.
        config_values["semantic_model_config"] = HubertConfig(
            **config_values["semantic_model_config"]
        )
        config = XcodecConfig(**config_values)
        self.processor = AutoFeatureExtractor.from_pretrained(root, local_files_only=True)
        self.model = host.maybe_compile(
            XcodecModel.from_pretrained(
                root,
                config=config,
                local_files_only=True,
                dtype=spec.dtype,
                attn_implementation="eager",
            )
            .to(spec.device)
            .eval(),
            spec,
        )
        self.bandwidth = float(spec.options.get("bandwidth") or 4.0)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        requested_codebooks = request.get("num_codebooks")
        if requested_codebooks is not None and int(requested_codebooks) not in (0, CODEBOOKS):
            raise self.host.Error(
                f"X-Codec requires num_codebooks in (0, {CODEBOOKS}), got {requested_codebooks}"
            )
        waveform = self.host.load_audio(str(self.host.required(request, "audio_path")), SAMPLE_RATE)
        if len(waveform) == 0 or len(waveform) > MAX_SAMPLES:
            raise self.host.Error(
                f"X-Codec expects 1..{MAX_SAMPLES} samples at {SAMPLE_RATE} Hz, got {len(waveform)}"
            )
        encoded = self.processor(waveform, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        padded_cpu = encoded["input_values"]
        expected_frames = (len(waveform) + HOP - 1) // HOP
        if tuple(padded_cpu.shape) != (1, 1, expected_frames * HOP):
            raise self.host.Error(f"unexpected X-Codec padded shape: {tuple(padded_cpu.shape)}")

        def run():
            import torch

            with _TF32_LOCK:
                prev_matmul = torch.backends.cuda.matmul.allow_tf32
                prev_cudnn = torch.backends.cudnn.allow_tf32
                try:
                    if self.spec.precision == "fp32":
                        torch.backends.cuda.matmul.allow_tf32 = False
                        torch.backends.cudnn.allow_tf32 = False
                    tensor = padded_cpu.to(device=self.spec.device, dtype=self.spec.dtype)
                    return self.model(tensor, bandwidth=self.bandwidth)
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = prev_matmul
                    torch.backends.cudnn.allow_tf32 = prev_cudnn

        out, model_ms = self.host.timed(run)
        audio = out.audio_values[0, 0, : len(waveform)].float()
        codebooks = int(out.audio_codes.shape[-2])
        frames = int(out.audio_codes.shape[-1])
        observation = self.host.tensor_observation(audio, artifact_base)
        seconds = int(audio.shape[-1]) / SAMPLE_RATE
        return self.host.invocation(
            {
                **observation,
                "sample_rate": SAMPLE_RATE,
                "audio_seconds": seconds,
                "input_audio_seconds": float(len(waveform)) / float(SAMPLE_RATE),
                "codebooks": codebooks,
                "frames": frames,
            },
            model_ms,
            realtime_factor=seconds / (model_ms / 1000.0) if model_ms > 0 else None,
        )
