# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PP-OCRv5 mobile PyTorch reference adapter for recognition and backbone feature extraction."""

from pathlib import Path
from typing import Any, Mapping


def _resolve_model_dir(model_source: str, kwargs: Mapping[str, Any]) -> Path:
    path = Path(model_source)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=model_source,
            revision=kwargs.get("revision"),
            local_files_only=bool(kwargs.get("local_files_only", False)),
        )
    )


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from families.pp_ocrv5_mobile_rec.tests.reference.recognize import Reference, processor

        self.spec, self.host = spec, host
        self._processor = processor
        model_dir = _resolve_model_dir(spec.model, spec.pretrained_kwargs())
        self.ref = Reference(model_dir)
        self.ref.weights = {k: v.to(spec.device) for k, v in self.ref.weights.items()}

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        if self.spec.operation == "generate" and request.get("prompt"):
            raise self.host.Error("pp_ocrv5_mobile_rec expects an empty prompt")
        image = self.host.load_image(str(self.host.required(request, "image_path")))
        pixels, _ = self._processor(image)
        pixels = pixels.to(self.spec.device)
        if self.spec.operation == "extract_features":
            def _extract():
                with torch.inference_mode():
                    return self.ref.features(pixels).flatten(2).transpose(1, 2).float()

            feat, model_ms = self.host.timed(_extract)
            arr = feat.cpu().numpy()
            obs = {
                "processed_images": 1,
                "feature_elements": int(arr.size),
                "last_hidden_state_shape": list(arr.shape),
            }
            return self.host.invocation(self.host.deferred_values(obs, {"last_hidden_state": arr}), model_ms)

        def _rec():
            with torch.inference_mode():
                return self.ref.logits(self.ref.features(pixels))

        logits, model_ms = self.host.timed(_rec)
        text, ids = self.ref.decode(logits.cpu())
        return self.host.invocation({"text": text, "token_ids": ids, "output_tokens": len(ids)}, model_ms)
