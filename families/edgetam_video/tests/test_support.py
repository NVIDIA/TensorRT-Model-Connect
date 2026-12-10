# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free ownership and CLI declaration checks for edgetam_video."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from tensorrt_model_connect import family_cli
from tensorrt_model_connect.model_support import ModelMetadata

from families.edgetam_video.support import describe

FAMILY = "edgetam_video"
HEAVY_MODULES = {
    "torch",
    "tensorrt",
    "transformers",
    "timm",
    "huggingface_hub",
    "safetensors",
    "PIL",
}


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

    # Fresh interpreter check with a sys.meta_path import hook installed BEFORE importing family_cli,
    # catching ordinary `import torch` / `from families.edgetam_video import model` statements too.
    repo_root = Path(__file__).resolve().parents[3]
    script = """
import os, sys
blocked = {"torch", "tensorrt", "transformers", "timm", "huggingface_hub", "safetensors", "PIL"}
class Blocker:
    def find_spec(self, fullname, path, target=None):
        top = fullname.split(".", 1)[0]
        if top in blocked or fullname.startswith("families.edgetam_video."):
            raise ImportError(f"blocked import: {fullname}")
        return None
sys.meta_path.insert(0, Blocker())
from tensorrt_model_connect import family_cli
(cmd,) = family_cli.load_family_cli("edgetam_video")["commands"]
assert (cmd["name"], cmd["executor"], cmd["handler"]) == ("track", "native", "track")
calls = []
family_cli.os.execv = lambda p, argv: (calls.append(argv[1:]), (_ for _ in ()).throw(SystemExit(0)))
try:
    family_cli.main(["edgetam_video", "track", "--help"])
except SystemExit as e:
    assert e.code == 0
try:
    family_cli.main(["edgetam_video", "track", "m.bundle", "--frame", "f0.png", "--point", "10,20,1"])
except SystemExit as e:
    assert e.code == 0
assert len(calls) == 1
"""
    env = {
        "PATH": "/usr/bin:/bin",
        "PYTHONPATH": f"{repo_root / 'core' / 'builder'}:{repo_root}",
    }
    proc = subprocess.run(
        [sys.executable, "-c", script], check=True, capture_output=True, text=True, env=env
    )
    assert "--frame" in proc.stdout
