# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from families.pi0.config import load_config


@pytest.fixture
def snapshot(tmp_path):
    camera = {"type": "VISUAL", "shape": [3, 480, 640]}
    config = {
        "type": "pi0", "n_obs_steps": 1, "chunk_size": 50, "n_action_steps": 50,
        "max_state_dim": 32, "max_action_dim": 32, "resize_imgs_with_padding": [224, 224],
        "empty_cameras": 0, "adapt_to_pi_aloha": False, "use_delta_joint_actions_aloha": False,
        "tokenizer_max_length": 48, "proj_width": 1024, "num_steps": 10, "use_cache": True,
        "attention_implementation": "eager", "input_features": {
            "observation.state": {"type": "STATE", "shape": [6]},
            "observation.images.front": camera, "observation.images.left": camera,
            "observation.images.right": camera,
        },
        "output_features": {"action": {"type": "ACTION", "shape": [6]}},
    }
    steps = [
        {"registry_name": "rename_observations_processor", "config": {"rename_map": {}}},
        {"registry_name": "to_batch_processor"},
        {"registry_name": "pi0_new_line_processor"},
        {"registry_name": "tokenizer_processor", "config": {
            "max_length": 48, "task_key": "task", "padding_side": "right",
            "padding": "max_length", "truncation": True, "tokenizer_name": "google/paligemma-3b-pt-224",
        }},
        {"registry_name": "device_processor"},
        {"registry_name": "normalizer_processor"},
    ]
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "policy_preprocessor.json").write_text(json.dumps({"steps": steps}))
    (tmp_path / "policy_postprocessor.json").write_text(json.dumps({"steps": [
        {"registry_name": "unnormalizer_processor"}, {"registry_name": "device_processor"},
    ]}))
    return tmp_path


def test_preserves_checkpoint_camera_order_and_token_geometry(snapshot):
    config = load_config(snapshot)
    assert config.cameras == ("observation.images.front", "observation.images.left", "observation.images.right")
    assert config.prefix_tokens == 816
    assert config.chunk_size == 50 and config.action_dim == 6


def test_does_not_ignore_a_saved_normalizer_state(snapshot):
    path = snapshot / "policy_preprocessor.json"
    content = json.loads(path.read_text())
    content["steps"][-1]["state_file"] = "stats.safetensors"
    path.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="processor statistics"):
        load_config(snapshot)


def test_rejects_aloha_joint_adapter(snapshot):
    path = snapshot / "config.json"
    config = json.loads(path.read_text())
    config["adapt_to_pi_aloha"] = True
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="adapt_to_pi_aloha"):
        load_config(snapshot)


def test_rejects_noninteger_shape_values(snapshot):
    path = snapshot / "config.json"
    content = json.loads(path.read_text())
    content["input_features"]["observation.images.front"]["shape"][0] = 3.0
    path.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="RGB cameras"):
        load_config(snapshot)


def test_rejects_nonobject_processor_steps(snapshot):
    path = snapshot / "policy_preprocessor.json"
    path.write_text(json.dumps({"steps": ["normalizer_processor"]}))
    with pytest.raises(ValueError, match="processor objects"):
        load_config(snapshot)


def test_rejects_duplicate_json_keys(snapshot):
    config_path = snapshot / "config.json"
    payload = config_path.read_text()
    config_path.write_text('{"adapt_to_pi_aloha": true, ' + payload[1:])
    with pytest.raises(ValueError, match="duplicate JSON key 'adapt_to_pi_aloha'"):
        load_config(snapshot)
