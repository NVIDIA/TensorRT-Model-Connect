# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.anyflow.model_config import VideoProfile, read_json, require_fields


def test_full_checkpoint_geometry() -> None:
    profile = VideoProfile(height=480, width=832, frames=81)
    assert profile.latent_shape == (21, 16, 60, 104)
    assert profile.patch_grid == (21, 30, 52)


@pytest.mark.parametrize(
    "height,width,frames",
    [(0, 832, 81), (480, 831, 81), (480, 832, 80), (480, 832, 85), (True, 832, 81)],
)
def test_rejects_unsupported_geometry(height, width, frames) -> None:
    with pytest.raises(ValueError):
        VideoProfile(height=height, width=width, frames=frames)


@pytest.mark.parametrize("value", [True, 1.0, None])
def test_integer_config_rejects_coercion(value) -> None:
    with pytest.raises(ValueError, match="num_layers"):
        require_fields({"num_layers": value}, {"num_layers": 1}, label="transformer")


@pytest.mark.parametrize("contents", ['{"shift": 1, "shift": 2}', '{"shift": Infinity}', "[]"])
def test_config_rejects_invalid_json(tmp_path, contents) -> None:
    path = tmp_path / "config.json"
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError):
        read_json(path)


def test_text_profile_matches_anyflow_pipeline_default() -> None:
    from families.anyflow.model_config import TEXT_TOKENS

    assert TEXT_TOKENS == 512
