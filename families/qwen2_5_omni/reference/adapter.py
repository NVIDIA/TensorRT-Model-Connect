# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qwen2.5-Omni Thinker's Transformers model for ``generate`` (``text_continuation``),
as tests/test_e2e.py runs it: disables audio output on Qwen2_5OmniConfig, loads
Qwen2_5OmniForConditionalGeneration, and runs text generation on ``.thinker``."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import (
            AutoTokenizer,
            Qwen2_5OmniConfig,
            Qwen2_5OmniForConditionalGeneration,
        )

        self.spec, self.host = spec, host
        pretrained = spec.pretrained_kwargs()
        self.tokenizer = AutoTokenizer.from_pretrained(spec.model, **pretrained)
        config = Qwen2_5OmniConfig.from_pretrained(spec.model, **pretrained)
        config.enable_audio_output = False
        complete = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            spec.model, config=config, **spec.model_kwargs(), attn_implementation="eager"
        ).eval().to(spec.device)
        self.model = host.maybe_compile(complete.thinker, spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        prompt = str(self.host.required(request, "prompt"))
        if request.get("use_chat_template"):
            inputs = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
            )
        else:
            inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = inputs.to(self.spec.device)
        kwargs: dict[str, Any] = {
            "max_new_tokens": int(request.get("max_new_tokens", 64)),
            "num_beams": int(request.get("num_beams", 1)),
        }
        temperature = float(request.get("temperature", 0.0))
        if temperature > 0.0:
            kwargs.update(do_sample=True, temperature=temperature)
            for key in ("top_k", "top_p", "min_p"):
                if key in request:
                    kwargs[key] = request[key]
        else:
            kwargs["do_sample"] = False
        if int(request.get("seed", -1)) >= 0:
            torch.manual_seed(int(request["seed"]))
        output, model_ms = self.host.timed(lambda: self.model.generate(**inputs, **kwargs))
        prompt_tokens = int(inputs["input_ids"].shape[1])
        token_ids = output[0, prompt_tokens:].tolist()
        text = self.tokenizer.decode(token_ids, skip_special_tokens=True)
        return self.host.invocation(
            {"output_tokens": len(token_ids), "token_ids": token_ids, "text": text},
            model_ms,
            prompt_tokens=prompt_tokens,
        )
