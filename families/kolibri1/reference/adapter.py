# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The official dequantized FP16 Kolibri reference used by the family E2E."""

import os
from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, FineGrainedFP8Config

        self.spec, self.host = spec, host
        # Do not retain all the source tensors alongside the packed experts during loading.
        os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"
        self.tokenizer = AutoTokenizer.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = AutoModelForCausalLM.from_pretrained(
            spec.model, device_map=spec.device_map, quantization_config=FineGrainedFP8Config(dequantize=True),
            attn_implementation="eager", experts_implementation="eager", **spec.model_kwargs()).eval()
        # The loader can retain BF16 or FP32 checkpoint parameters. Keep rotary and routing
        # buffers at their native precision, as the E2E oracle does.
        with torch.no_grad():
            for parameter in self.model.parameters():
                if parameter.dtype in (torch.bfloat16, torch.float32):
                    parameter.data = parameter.data.to(dtype=spec.dtype)
        for layer in self.model.model.layers:
            gate = layer.mlp.gate
            gate.e_score_correction_bias = gate.e_score_correction_bias.float()

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        prompt = str(self.host.required(request, "prompt"))
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.spec.device)
        length = inputs["input_ids"].shape[1]
        limit = int(request.get("max_new_tokens", 32))
        output, model_ms = self.host.timed(lambda: self.model.generate(
            **inputs, max_new_tokens=limit, do_sample=False))
        ids = output[0, length:].tolist()
        text = self.tokenizer.decode(ids, skip_special_tokens=True)
        return self.host.invocation({"text": text, "token_ids": ids, "output_tokens": len(ids)},
                                    model_ms, prompt_tokens=length)
