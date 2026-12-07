# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import pytest

from families.joyimage.model import _prompt_layout, _scheduler, _validate_tokenizer_model
from families.joyimage.rope import rotary_angles, text_angles
from families.joyimage.weights import read_json, read_safetensors


def test_two_image_slots_have_independent_rotary_frame_coordinates():
    result = rotary_angles(2, 2, 3, (4, 4, 4), 100)
    assert result.shape == (12, 6)
    np.testing.assert_allclose(result[0], [0, 0, 0, 0, 0, 0])
    np.testing.assert_allclose(result[5], [0, 0, 1, 0.1, 2, 0.2])
    np.testing.assert_allclose(result[6], [1, 0.1, 0, 0, 0, 0])
    np.testing.assert_allclose(result[11], [1, 0.1, 1, 0.1, 2, 0.2])


def test_qwen_text_positions_resume_after_largest_visual_coordinate():
    result = text_angles(10, 2, 2, 3, 8, 1.0, (2, 1, 1))
    np.testing.assert_array_equal(
        result,
        [
            [0, 0, 0, 0],
            [1, 1, 1, 1],
            [2, 2, 2, 2],
            [2, 2, 3, 2],
            [2, 2, 4, 2],
            [2, 3, 2, 2],
            [2, 3, 3, 2],
            [2, 3, 4, 2],
            [5, 5, 5, 5],
            [6, 6, 6, 6],
        ],
    )


def test_checkpoint_json_rejects_duplicate_keys(tmp_path):
    config = tmp_path / "config.json"
    config.write_text('{"vision": {"patch_size": 16, "patch_size": 14}}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JoyImage JSON key"):
        read_json(config)


@pytest.mark.parametrize(
    "override", [{"dropout": 0.1}, {"merges": ["a b"]}, {"byte_fallback": True}]
)
def test_builder_rejects_tokenizer_options_native_cannot_execute(override):
    from tokenizers.pre_tokenizers import ByteLevel

    vocab = {symbol: i for i, symbol in enumerate(ByteLevel.alphabet())}
    model = {"type": "BPE", "merges": [["a", "b"]], "vocab": vocab} | override
    with pytest.raises(ValueError, match="JoyImage"):
        _validate_tokenizer_model(model, [])


def test_builder_rejects_bpe_without_full_byte_alphabet():
    from tokenizers.pre_tokenizers import ByteLevel

    vocab = {symbol: i for i, symbol in enumerate(ByteLevel.alphabet()[:-1])}
    with pytest.raises(ValueError, match="ByteLevel base symbol"):
        _validate_tokenizer_model({"type": "BPE", "merges": [], "vocab": vocab}, [])


def test_local_checkpoint_override_reports_no_verified_revision(monkeypatch, tmp_path):
    from families.joyimage.tests.test_e2e import _checkpoint

    monkeypatch.setenv("TRTMC_JOYIMAGE_MODEL_DIR", str(tmp_path))
    assert _checkpoint() == (tmp_path, {"source": "local_override"})


def test_image_comparison_rejects_damage_inside_green_ball(tmp_path):
    from PIL import Image

    from families.joyimage.tests.test_e2e import _compare, _source_image

    size = (1024, 1024)
    source = tmp_path / "source.png"
    reference = tmp_path / "reference.png"
    native = tmp_path / "native.png"
    _source_image(source, size)
    with Image.open(source) as image:
        expected = np.array(image.convert("RGB"))
    expected[:, :512] = expected[:, :512, ::-1]
    Image.fromarray(expected).save(reference)
    _compare(reference, reference, source, size)
    expected[480:544, 680:744] = 0
    Image.fromarray(expected).save(native)
    with pytest.raises(AssertionError, match="green_ball_changed_fraction"):
        _compare(native, reference, source, size)


@pytest.mark.parametrize("shift", [1e-24, 1e20])
def test_builder_rejects_schedule_that_cannot_decrease_to_zero(tmp_path, shift):
    directory = tmp_path / "scheduler"
    directory.mkdir()
    (directory / "scheduler_config.json").write_text(
        json.dumps(
            {
                "_class_name": "FlowMatchEulerDiscreteScheduler",
                "num_train_timesteps": 1000,
                "shift": shift,
            }
        )
    )
    with pytest.raises(ValueError, match="sigma"):
        _scheduler(tmp_path)


@pytest.mark.parametrize("theta", [1e-50, 1e-40])
def test_both_rotary_layouts_reject_unrepresentable_angles(theta):
    with pytest.raises(ValueError, match="rotary"):
        rotary_angles(2, 2, 3, (128, 128, 128), theta)
    with pytest.raises(ValueError, match="rotary"):
        text_angles(10, 2, 2, 3, 128, theta, (24, 20, 20))


def test_safetensors_reject_integer_checkpoint_weights(tmp_path):
    from safetensors.numpy import save_file

    save_file({"layer.weight": np.ones((2, 2), dtype=np.int32)}, tmp_path / "weights.safetensors")
    with pytest.raises(ValueError, match="layer.weight.*dtype"):
        read_safetensors(tmp_path)


@pytest.mark.parametrize("setting", ["padding", "truncation"])
def test_template_rejects_serialized_tokenizer_length_overrides(tmp_path, setting):
    directory = tmp_path / "processor"
    directory.mkdir()
    (directory / "tokenizer.json").write_text(json.dumps({setting: {}}))
    with pytest.raises(ValueError, match="disable padding and truncation"):
        _prompt_layout(tmp_path, 1, 32, None)
