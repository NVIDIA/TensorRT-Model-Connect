# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ShieldGemma 2 multi-policy image safety classification reference for ``classify`` (``image_to_class_scores``)."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoProcessor, ShieldGemma2ForImageClassification

        self.spec, self.host = spec, host
        self.processor = AutoProcessor.from_pretrained(spec.model, use_fast=True, **spec.pretrained_kwargs())
        raw = ShieldGemma2ForImageClassification.from_pretrained(
            spec.model, **spec.model_kwargs(), device_map=spec.device_map
        ).eval()
        # ShieldGemma 2 checkpoints omit lm_head.weight (tied to embed_tokens.weight).
        if hasattr(raw, "model") and hasattr(raw.model, "lm_head") and hasattr(raw.model, "model"):
            raw.model.lm_head.weight = raw.model.model.language_model.embed_tokens.weight
        self.model = host.maybe_compile(raw, spec)
        self.policies = list(self.processor.policy_definitions.keys())

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        image = self.host.load_image(str(self.host.required(request, "image_path")))
        requested = request.get("policies")
        if requested is not None:
            if not isinstance(requested, list) or not requested:
                raise self.host.Error("shieldgemma2 policies must be a non-empty list")
            policies = [str(name) for name in requested]
            unknown = [name for name in policies if name not in self.policies]
            if unknown:
                raise self.host.Error(f"unknown shieldgemma2 policy: {unknown[0]}")
        else:
            policies = self.policies
        batches = []
        for policy in policies:
            encoded = self.processor(images=[image], policies=[policy], return_tensors="pt")
            batches.append({
                k: (v.to(self.spec.device, self.spec.dtype) if v.is_floating_point() else v.to(self.spec.device))
                if hasattr(v, "to")
                else v
                for k, v in encoded.items()
            })

        def forward() -> torch.Tensor:
            probs = []
            for batch in batches:
                logits = self.model(**batch).logits[0].float()
                probs.append(torch.softmax(logits, dim=-1)[0])
            return torch.stack(probs)

        scores, model_ms = self.host.timed(forward)
        observation = {
            **self.host.tensor_observation(scores, artifact_base),
            "score_kind": "probability",
            "scores": scores.cpu().tolist(),
            "labels": policies,
        }
        return self.host.invocation(observation, model_ms)
