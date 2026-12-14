# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the legacy LeRobot Pi 0 policy and saved processor contract."""

from dataclasses import dataclass
import json
from pathlib import Path


IMAGE_TOKENS = 256
_LEGACY_FIELDS = {
    "type": "pi0",
    "n_obs_steps": 1,
    "chunk_size": 50,
    "n_action_steps": 50,
    "max_state_dim": 32,
    "max_action_dim": 32,
    "resize_imgs_with_padding": [224, 224],
    "empty_cameras": 0,
    "adapt_to_pi_aloha": False,
    "use_delta_joint_actions_aloha": False,
    "tokenizer_max_length": 48,
    "proj_width": 1024,
    "num_steps": 10,
    "use_cache": True,
    "attention_implementation": "eager",
}
_PRE_STEPS = (
    "rename_observations_processor",
    "to_batch_processor",
    "pi0_new_line_processor",
    "tokenizer_processor",
    "device_processor",
    "normalizer_processor",
)
_POST_STEPS = ("unnormalizer_processor", "device_processor")


@dataclass(frozen=True)
class PolicyConfig:
    cameras: tuple[str, ...]
    camera_height: int
    camera_width: int
    state_dim: int
    action_dim: int
    tokenizer_max_length: int = 48
    max_state_dim: int = 32
    max_action_dim: int = 32
    chunk_size: int = 50
    num_inference_steps: int = 10

    @property
    def camera_slots(self) -> int:
        return len(self.cameras)

    @property
    def prefix_tokens(self) -> int:
        return self.camera_slots * IMAGE_TOKENS + self.tokenizer_max_length


def _unique_fields(items):
    fields = {}
    for key, value in items:
        if key in fields:
            raise ValueError(f"Pi 0 config contains duplicate JSON key {key!r}")
        fields[key] = value
    return fields


def _load(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        data = json.load(stream, object_pairs_hook=_unique_fields)
    if not isinstance(data, dict):
        raise ValueError(f"Pi 0 {path.name} must contain a JSON object")
    return data


def _same_json(actual, expected) -> bool:
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            _same_json(actual[key], value) for key, value in expected.items()
        )
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _same_json(item, value) for item, value in zip(actual, expected, strict=True)
        )
    return actual == expected


def _processor(path: Path, expected: tuple[str, ...]) -> list[dict]:
    steps = _load(path).get("steps")
    if not isinstance(steps, list) or any(not isinstance(step, dict) for step in steps):
        raise ValueError(f"Pi 0 {path.name} requires a list of processor objects")
    if tuple(step.get("registry_name") for step in steps) != expected:
        raise ValueError(f"Pi 0 {path.name} has an unsupported processor order")
    configs = []
    for step in steps:
        config = step.get("config", {})
        if not isinstance(config, dict):
            raise ValueError(f"Pi 0 {path.name} requires processor config objects")
        if "state_file" in step or "stats" in config:
            raise ValueError(f"Pi 0 {path.name} has unsupported processor statistics")
        configs.append(config)
    return configs


def load_config(model_dir: str | Path) -> PolicyConfig:
    root = Path(model_dir)
    data = _load(root / "config.json")
    for key, expected in _LEGACY_FIELDS.items():
        observed = data.get(key)
        if not _same_json(observed, expected):
            raise ValueError(f"Pi 0 legacy config requires {key}={expected!r}, got {observed!r}")

    features = data.get("input_features", {})
    outputs = data.get("output_features", {})
    state = {"type": "STATE", "shape": [6]}
    action = {"type": "ACTION", "shape": [6]}
    if not isinstance(features, dict):
        raise ValueError("Pi 0 input_features must be an object")
    cameras = tuple(name for name in features if name.startswith("observation.images."))
    camera = {"type": "VISUAL", "shape": [3, 480, 640]}
    expected_inputs = {"observation.state": state, **dict.fromkeys(cameras, camera)}
    if len(cameras) != 3 or not _same_json(features, expected_inputs) or not _same_json(outputs, {"action": action}):
        raise ValueError("Pi 0 legacy checkpoint requires three 480x640 RGB cameras and six state/action values")

    rename, _, _, tokenizer, _, _ = _processor(root / "policy_preprocessor.json", _PRE_STEPS)
    _processor(root / "policy_postprocessor.json", _POST_STEPS)
    tokenizer_contract = {
        "max_length": 48, "task_key": "task", "padding_side": "right", "padding": "max_length",
        "truncation": True, "tokenizer_name": "google/paligemma-3b-pt-224",
    }
    if rename.get("rename_map") or not _same_json(tokenizer, tokenizer_contract):
        raise ValueError("Pi 0 legacy checkpoint has unsupported observation renaming or tokenizer settings")
    return PolicyConfig(cameras, 480, 640, 6, 6)
