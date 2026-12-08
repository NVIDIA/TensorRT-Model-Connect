# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free ownership and CLI declaration checks for edgetam_video."""

from __future__ import annotations

import pytest
from tensorrt_model_connect import family_cli
from tensorrt_model_connect.model_support import ModelMetadata

from families.edgetam_video.support import describe

FAMILY = "edgetam_video"
HEAVY_MODULES = {"torch", "tensorrt", "transformers", "timm", "huggingface_hub"}


def test_matches_edgetam_video_metadata() -> None:
    by_type = describe(ModelMetadata(config={"model_type": "edgetam_video"}, model_index={}))
    assert by_type is not None
    assert by_type.default_task == "frames_points_to_mask_tracks"
    assert by_type.default_precision == "fp32"
    assert by_type.tasks == (
        "frames_points_to_mask_tracks",
        "frames_box_to_mask_tracks",
        "frames_mask_to_mask_tracks",
    )

    by_arch = describe(
        ModelMetadata(config={"architectures": ["EdgeTamVideoModel"]}, model_index={})
    )
    assert by_arch is not None
    assert by_arch.default_task == "frames_points_to_mask_tracks"


def test_does_not_claim_unrelated_or_image_only_edgetam() -> None:
    assert (
        describe(
            ModelMetadata(
                config={"model_type": "edgetam", "architectures": ["EdgeTamModel"]},
                model_index={},
            )
        )
        is None
    )
    assert (
        describe(
            ModelMetadata(
                config={"model_type": "sam2_video", "architectures": ["Sam2VideoModel"]},
                model_index={},
            )
        )
        is None
    )
    assert describe(ModelMetadata(config={"model_type": "sam2"}, model_index={})) is None
    assert describe(ModelMetadata(config={}, model_index={})) is None


def test_cli_declaration_and_help_load_no_heavy_modules(monkeypatch, capsys) -> None:
    original = family_cli.importlib.import_module

    def guarded(name, *args, **kwargs):
        assert not name.startswith(f"families.{FAMILY}.") and name not in HEAVY_MODULES, name
        return original(name, *args, **kwargs)

    monkeypatch.setattr(family_cli.importlib, "import_module", guarded)

    (cmd,) = family_cli.load_family_cli(FAMILY)["commands"]
    assert (cmd["name"], cmd["executor"], cmd["handler"]) == ("track", "native", "track")
    args = {arg["name"]: arg for arg in cmd["arguments"]}
    assert args["frames"]["required"] is True
    assert "default" not in args["prompt_frame"]
    assert "default" not in args["object_id"]

    with pytest.raises(SystemExit) as help_exit:
        family_cli.main([FAMILY, "track", "--help"])
    assert help_exit.value.code == 0
    out = capsys.readouterr().out
    assert "--frame" in out and "--point" in out and "--box" in out and "--mask" in out

    calls: list[list[str]] = []
    monkeypatch.setattr(
        family_cli.os,
        "execv",
        lambda path, argv: (calls.append(argv[1:]), (_ for _ in ()).throw(SystemExit(0))),
    )
    valid_argv = [
        FAMILY,
        "track",
        "m.bundle",
        "--frame",
        "f0.png",
        "--point",
        "10,20,1",
    ]
    with pytest.raises(SystemExit) as ok_exit:
        family_cli.main(valid_argv)
    assert ok_exit.value.code == 0 and calls == [valid_argv]

    with pytest.raises(SystemExit) as bad_exit:
        family_cli.main([FAMILY, "track", "m.bundle"])
    assert bad_exit.value.code == 2 and len(calls) == 1
