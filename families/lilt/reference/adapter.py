# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LiLT's Transformers reference for ``encode_document``
(``document_words_to_token_features``), matching families/lilt/tests/test_e2e.py."""

from pathlib import Path
from typing import Any, Mapping


def _checkpoint_dir(spec: Any) -> Path:
    path = Path(spec.model)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=spec.model, revision=spec.revision))


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from tokenizers import Tokenizer
        from transformers import LiltModel

        self.spec, self.host = spec, host
        checkpoint = _checkpoint_dir(spec)
        self.tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
        self.model = host.maybe_compile(LiltModel.from_pretrained(
            str(checkpoint), **spec.model_kwargs(), add_pooling_layer=False
        ).to(spec.device, spec.dtype).eval(), spec)
        self.length = int(spec.options.get("max_sequence_length") or 128)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        image = self.host.load_image(str(self.host.required(request, "image_path")))
        raw_words = list(self.host.required(request, "words"))
        normalized = bool(request.get("normalized_boxes", False))
        encoding = self.tokenizer.encode([str(item["text"]) for item in raw_words], is_pretokenized=True)
        encoding.truncate(self.length)
        encoding.pad(self.length, pad_id=1, pad_token="<pad>")
        boxes = []
        for word_id in encoding.word_ids:
            if word_id is None:
                boxes.append([0, 0, 0, 0])
            else:
                box = [float(v) for v in raw_words[word_id]["box"]]
                if normalized:
                    boxes.append([int(1000 * v) for v in box])
                else:
                    boxes.append([
                        int(1000 * box[0] / image.width), int(1000 * box[1] / image.height),
                        int(1000 * box[2] / image.width), int(1000 * box[3] / image.height),
                    ])
        input_ids = torch.tensor([encoding.ids], dtype=torch.long, device=self.spec.device)
        attention_mask = torch.tensor([encoding.attention_mask], dtype=torch.long, device=self.spec.device)
        bbox = torch.tensor([boxes], dtype=torch.long, device=self.spec.device)
        hidden, model_ms = self.host.timed(
            lambda: self.model(input_ids=input_ids, attention_mask=attention_mask, bbox=bbox)
            .last_hidden_state[0]
            .float()
        )
        return self.host.invocation({
            "encoded_documents": 1,
            "values": hidden.flatten().cpu().tolist(),
            "shape": list(hidden.shape),
        }, model_ms)
