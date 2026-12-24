# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""xLSTM pure-PyTorch reference for ``generate`` (overrides strict kernel dataclass fields to native kernels)."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedTokenizerFast

        self.spec, self.host = spec, host
        pretrained = spec.pretrained_kwargs()
        config = AutoConfig.from_pretrained(
            spec.model,
            chunkwise_kernel="chunkwise--native_autograd",
            sequence_kernel="native_sequence__native",
            step_kernel="native",
            autocast_kernel_dtype="float32",
            inference_state_dtype="float32",
            **pretrained,
        )
        self.tokenizer = PreTrainedTokenizerFast.from_pretrained(spec.model, **pretrained)
        raw = AutoModelForCausalLM.from_pretrained(
            spec.model,
            config=config,
            device_map=spec.device_map,
            **spec.model_kwargs(),
        ).eval()
        self.model = host.maybe_compile(raw, spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        prompt = str(self.host.required(request, "prompt"))
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.spec.device)
        limit = int(request.get("max_new_tokens", 16))
        eos_id = getattr(self.tokenizer, "eos_token_id", None)

        def forward() -> list[int]:
            token = inputs["input_ids"]
            cache = None
            generated: list[int] = []
            for _ in range(limit):
                result = self.model(input_ids=token, cache_params=cache, use_cache=True)
                cache = result.cache_params
                next_id = int(result.logits[0, -1].argmax().item())
                generated.append(next_id)
                if eos_id is not None and next_id == eos_id:
                    break
                token = torch.tensor([[next_id]], dtype=torch.long, device=self.spec.device)
            return generated

        ids, model_ms = self.host.timed(forward)
        text = self.tokenizer.decode(ids, skip_special_tokens=True)
        return self.host.invocation({"text": text, "token_ids": ids, "output_tokens": len(ids)}, model_ms)
