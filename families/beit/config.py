# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the DiT Base encoder and its RVL-CDIP classification head."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

IMAGE_SIZE = 224
PATCH_SIZE = 16
WIDTH = 768
HEADS = 12
LAYERS = 12
MLP_WIDTH = 3072
PATCH_COUNT = (IMAGE_SIZE // PATCH_SIZE) ** 2
CHECKPOINT_ID = "microsoft/dit-base-finetuned-rvlcdip"
LABELS = (
    "letter",
    "form",
    "email",
    "handwritten",
    "advertisement",
    "scientific report",
    "scientific publication",
    "specification",
    "file folder",
    "news article",
    "budget",
    "invoice",
    "presentation",
    "questionnaire",
    "resume",
    "memo",
)


@dataclass(frozen=True)
class Config:
    eps: float
    labels: tuple[str, ...]

    def weight_shapes(self) -> dict[str, tuple[int, ...]]:
        shapes = {
            "beit.embeddings.cls_token": (1, 1, WIDTH),
            "beit.embeddings.position_embeddings": (1, PATCH_COUNT + 1, WIDTH),
            "beit.embeddings.patch_embeddings.projection.weight": (
                WIDTH,
                3,
                PATCH_SIZE,
                PATCH_SIZE,
            ),
            "beit.embeddings.patch_embeddings.projection.bias": (WIDTH,),
            "beit.pooler.layernorm.weight": (WIDTH,),
            "beit.pooler.layernorm.bias": (WIDTH,),
            "classifier.weight": (len(self.labels), WIDTH),
            "classifier.bias": (len(self.labels),),
        }
        for index in range(LAYERS):
            prefix = f"beit.encoder.layer.{index}"
            for name in ("lambda_1", "lambda_2"):
                shapes[f"{prefix}.{name}"] = (WIDTH,)
            for name in ("layernorm_before", "layernorm_after"):
                shapes[f"{prefix}.{name}.weight"] = (WIDTH,)
                shapes[f"{prefix}.{name}.bias"] = (WIDTH,)
            for name in ("query", "key", "value"):
                projection = f"{prefix}.attention.attention.{name}"
                shapes[f"{projection}.weight"] = (WIDTH, WIDTH)
                if name != "key":
                    shapes[f"{projection}.bias"] = (WIDTH,)
            for name, inputs, outputs in (
                ("attention.output.dense", WIDTH, WIDTH),
                ("intermediate.dense", WIDTH, MLP_WIDTH),
                ("output.dense", MLP_WIDTH, WIDTH),
            ):
                shapes[f"{prefix}.{name}.weight"] = (outputs, inputs)
                shapes[f"{prefix}.{name}.bias"] = (outputs,)
        return shapes


def _require_fields(data, expected):
    for key, value in expected.items():
        actual = data.get(key)
        if type(actual) is not type(value) or actual != value:
            raise ValueError(f"BEiT requires {key}={value!r}, got {actual!r}")


def _positive_float(config, key):
    value = config.get(key)
    if type(value) not in (int, float) or not 0 < value <= 1 or not math.isfinite(value):
        raise ValueError(f"BEiT requires {key} in (0, 1]")
    return float(value)


def _unique_keys(pairs):
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError(f"BEiT config has duplicate key {key!r}")
        data[key] = value
    return data


def _read_object(path):
    loaded = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)
    if not isinstance(loaded, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return loaded


def load_config(directory: Path) -> Config:
    config = _read_object(directory / "config.json")
    _require_fields(
        config,
        {
            "model_type": "beit",
            "architectures": ["BeitForImageClassification"],
            "image_size": IMAGE_SIZE,
            "patch_size": PATCH_SIZE,
            "num_channels": 3,
            "hidden_size": WIDTH,
            "intermediate_size": MLP_WIDTH,
            "num_attention_heads": HEADS,
            "num_hidden_layers": LAYERS,
            "hidden_act": "gelu",
            "use_absolute_position_embeddings": True,
            "use_relative_position_bias": False,
            "use_shared_relative_position_bias": False,
            "use_mean_pooling": True,
            "use_mask_token": False,
            "id2label": {str(index): label for index, label in enumerate(LABELS)},
        },
    )
    _positive_float(config, "layer_scale_init_value")
    eps = _positive_float(config, "layer_norm_eps")
    if eps < 1.17549435e-38:
        raise ValueError("BEiT requires layer_norm_eps representable as a normal FP32 value")
    processor = _read_object(directory / "preprocessor_config.json")
    _require_fields(
        processor,
        {
            "size": IMAGE_SIZE,
            "do_resize": True,
            "resample": 2,
            "do_center_crop": False,
            "do_normalize": True,
            "image_mean": [0.5] * 3,
            "image_std": [0.5] * 3,
        },
    )
    if (
        processor.get("do_rescale", True) is not True
        or processor.get("rescale_factor", 1 / 255) != 1 / 255
    ):
        raise ValueError("BEiT requires rescaling byte images by 1/255")
    return Config(eps=eps, labels=LABELS)
