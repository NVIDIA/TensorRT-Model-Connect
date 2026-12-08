# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Transformers MusicGen Melody reference adapter for text-to-audio."""

import math
from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        if getattr(spec, "mode", None) == "compile":
            raise ValueError(
                "MusicGen Melody reference adapter supports eager mode only; "
                "compile mode is not supported"
            )
        from transformers import AutoTokenizer, MusicgenMelodyForConditionalGeneration

        self.spec, self.host = spec, host
        self.tokenizer = AutoTokenizer.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = MusicgenMelodyForConditionalGeneration.from_pretrained(
            spec.model,
            attn_implementation="eager",
            device_map=spec.device_map,
            **spec.model_kwargs(),
        ).eval()
        self.max_new_tokens = int(spec.options["max_new_tokens"])

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        prompt = str(self.host.required(request, "prompt"))
        do_sample = request.get("do_sample", True)
        if type(do_sample) is not bool:
            raise ValueError("do_sample must be a boolean")
        guidance_scale = request.get("guidance_scale", 3.0)
        if (
            type(guidance_scale) not in (int, float)
            or not math.isfinite(guidance_scale)
            or guidance_scale < 1.0
        ):
            raise ValueError("guidance_scale must be finite and >= 1.0")
        top_k = request.get("top_k", 50)
        if type(top_k) is not int or top_k < 0 or top_k > 2048:
            raise ValueError("top_k must be an integer in [0, 2048]")
        temperature = request.get("temperature", 1.0)
        if (
            type(temperature) not in (int, float)
            or not math.isfinite(temperature)
            or temperature <= 0.0
        ):
            raise ValueError("temperature must be finite and > 0")
        seed = request.get("seed", 0)
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a non-negative integer")

        gen_kwargs: dict[str, Any] = {
            "do_sample": do_sample,
            "guidance_scale": float(guidance_scale),
            "max_new_tokens": self.max_new_tokens,
            "use_cache": False,
        }
        if do_sample:
            gen_kwargs["top_k"] = top_k
            gen_kwargs["temperature"] = float(temperature)

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.spec.device)

        def _run_generate():
            if not do_sample:
                return self.model.generate(**inputs, **gen_kwargs)
            import torch

            devices = (
                [torch.cuda.current_device()]
                if str(self.spec.device).startswith("cuda") and torch.cuda.is_available()
                else []
            )
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(seed)
                if devices:
                    torch.cuda.manual_seed(seed)
                return self.model.generate(**inputs, **gen_kwargs)

        waveform, model_ms = self.host.timed(_run_generate)
        rate = self.model.config.audio_encoder.sampling_rate
        samples = waveform[0, 0]
        observation = self.host.tensor_observation(samples, artifact_base)
        return self.host.invocation(
            {
                **observation,
                "sample_rate": rate,
                "audio_seconds": samples.numel() / rate,
            },
            model_ms,
        )
