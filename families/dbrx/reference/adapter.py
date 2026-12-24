# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DBRX Transformers 5.2 reference for ``generate`` (syncs ffn hidden_size, rope_theta, and expert transpose)."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedTokenizerFast

        self.spec, self.host = spec, host
        pretrained = spec.pretrained_kwargs()
        cfg = AutoConfig.from_pretrained(spec.model, **pretrained)
        cfg.ffn_config.hidden_size = cfg.d_model
        cfg.rope_parameters = {"rope_type": "default", "rope_theta": float(cfg.attn_config.rope_theta)}
        self.tokenizer = PreTrainedTokenizerFast.from_pretrained(spec.model, **pretrained)
        raw = AutoModelForCausalLM.from_pretrained(
            spec.model,
            config=cfg,
            attn_implementation="eager",
            device_map=spec.device_map,
            **spec.model_kwargs(),
        ).eval()
        for block in raw.transformer.blocks:
            mlp = block.ffn.experts.mlp

            def _expert_forward(x, expert_w1, expert_v1, expert_w2, act=mlp.activation_fn):
                gate_proj = act(x.matmul(expert_w1.T))
                up_proj = x.matmul(expert_v1.T)
                return (gate_proj * up_proj).matmul(expert_w2)

            mlp.forward = _expert_forward
        self.model = host.maybe_compile(raw, spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        prompt = str(self.host.required(request, "prompt"))
        inputs = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(self.spec.device)
        limit = int(request.get("max_new_tokens", 16))
        prefix = int(inputs["input_ids"].shape[1])
        output, model_ms = self.host.timed(
            lambda: self.model.generate(**inputs, do_sample=False, max_new_tokens=limit)
        )
        ids = output[0, prefix:].tolist()
        text = self.tokenizer.decode(ids, skip_special_tokens=True)
        return self.host.invocation({"text": text, "token_ids": ids, "output_tokens": len(ids)}, model_ms)
