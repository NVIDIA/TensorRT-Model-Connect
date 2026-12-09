# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""VibeVoice-ASR with the checkpoint and deterministic acoustic encoder used by E2E."""

import json
from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        import torch
        from transformers import VibeVoiceAsrConfig, VibeVoiceAsrForConditionalGeneration, VibeVoiceAsrProcessor

        self.spec, self.host = spec, host
        config = VibeVoiceAsrConfig.from_pretrained(spec.model, **spec.pretrained_kwargs())
        config.acoustic_tokenizer_encoder_config.vae_std = 0.0
        torch.backends.cuda.enable_cudnn_sdp(False)
        self.model = VibeVoiceAsrForConditionalGeneration.from_pretrained(
            spec.model, config=config, device_map=spec.device_map, **spec.model_kwargs()).eval()
        self.processor = VibeVoiceAsrProcessor.from_pretrained(spec.model, **spec.pretrained_kwargs())

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        path = str(self.host.required(request, "audio_path"))
        sample_rate = self.processor.feature_extractor.sampling_rate
        audio = self.host.load_audio(path, sample_rate)
        inputs = self.processor.apply_transcription_request(
            audio=audio, prompt=request.get("context_info")).to(self.spec.device, dtype=self.spec.dtype)
        prefix = inputs["input_ids"].shape[1]
        limit = int(request.get("max_new_tokens", 128))
        output, model_ms = self.host.timed(lambda: self.model.generate(
            **inputs, max_new_tokens=limit, do_sample=False))
        ids = output[0, prefix:].tolist()
        try:
            text = self.processor.decode(ids, return_format="transcription_only")
        except json.JSONDecodeError:
            # A generation cut off at the request's token limit can end within a segment.
            text = self.processor.tokenizer.decode(ids, skip_special_tokens=True)
        seconds = len(audio) / sample_rate
        return self.host.invocation(
            {"text": text, "token_ids": ids, "output_tokens": len(ids), "input_audio_seconds": seconds},
            model_ms, realtime_factor=seconds / (model_ms / 1000.0))
