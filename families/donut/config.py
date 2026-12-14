# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration supported by the Donut IRS Tax Docs Classifier family."""

import json
from pathlib import Path

HEIGHT = 2560
WIDTH = 1920
DEPTHS = (2, 2, 14, 2)
HEADS = (4, 8, 16, 32)
CLASS_COUNT = 22
VOCABULARY = "hsarfraz/donut-irs-tax-docs-classifier"

_MODEL_FIELDS = {
    "model_type": "donut-swin",
    "architectures": ["DonutForImageClassification"],
    "image_size": [HEIGHT, WIDTH],
    "embed_dim": 128,
    "num_channels": 3,
    "patch_size": 4,
    "window_size": 10,
    "depths": list(DEPTHS),
    "num_heads": list(HEADS),
    "hidden_size": 1024,
    "mlp_ratio": 4.0,
    "hidden_act": "gelu",
    "qkv_bias": True,
    "use_absolute_embeddings": False,
    "layer_norm_eps": 1e-5,
}
_PROCESSOR_FIELDS = {
    "image_processor_type": "DonutImageProcessor",
    "size": {"height": HEIGHT, "width": WIDTH},
    "resample": 2,
    "do_align_long_axis": False,
    "do_resize": True,
    "do_thumbnail": True,
    "do_pad": True,
    "do_rescale": True,
    "do_normalize": True,
    "image_mean": [0.5] * 3,
    "image_std": [0.5] * 3,
    "rescale_factor": 1 / 255,
}


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Donut metadata contains a duplicate key: {key}")
        result[key] = value
    return result


def _read_config(path: Path, expected: dict) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    if not isinstance(config, dict):
        raise ValueError(f"Donut {path.name} must contain a JSON object")
    for field, value in expected.items():
        # JSON representations distinguish booleans and integers, including nested values.
        if json.dumps(config.get(field), sort_keys=True) != json.dumps(value, sort_keys=True):
            raise ValueError(f"Donut {path.name} has unsupported {field}")
    return config


def read_labels(model_dir: Path) -> list[str]:
    config = _read_config(model_dir / "config.json", _MODEL_FIELDS)
    _read_config(model_dir / "preprocessor_config.json", _PROCESSOR_FIELDS)
    mapping = config.get("id2label")
    keys = [str(index) for index in range(CLASS_COUNT)]
    if not isinstance(mapping, dict) or set(mapping) != set(keys):
        raise ValueError("Donut class IDs must be contiguous and match the classifier width")
    labels = [mapping[key] for key in keys]
    if any(not isinstance(label, str) or not label or "\x00" in label for label in labels):
        raise ValueError("Donut requires nonempty class labels without NUL bytes")
    reverse = {label: index for index, label in enumerate(labels)}
    if len(reverse) != CLASS_COUNT or json.dumps(reverse, sort_keys=True) != json.dumps(
        config.get("label2id"), sort_keys=True
    ):
        raise ValueError("Donut id2label and label2id must be inverse vocabularies")
    return labels
