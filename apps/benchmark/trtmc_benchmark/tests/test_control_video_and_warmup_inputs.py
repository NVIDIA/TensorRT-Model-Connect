# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from array import array
from pathlib import Path

import numpy as np
import pytest

from trtmc_benchmark.catalog import ManifestCatalog, resolve_case
from trtmc_benchmark.prepared_inputs import is_recipe, materialize
from trtmc_benchmark.task_adapters import resolve_task_case
from trtmc_benchmark.types import BenchmarkError

REPO = Path(__file__).resolve().parents[4]
TASK = "images_state_text_to_action_chunk"


def _frame(root: Path) -> None:
    frame = root / "data/recorded_observation/ep0000_f000"
    frame.mkdir(parents=True)
    (frame / "observation.json").write_text(json.dumps({"state": [0.5], "task": "pick"}))


def test_recorded_clips_become_frame_recipes_from_the_staged_external_files(tmp_path, monkeypatch):
    root = tmp_path / "families/robot/tests"
    _frame(root)
    staged = tmp_path / "staged"
    staged.mkdir()
    (staged / "front.mp4").write_bytes(b"clip")
    case = {"inputs": {"frame": "data/recorded_observation/ep0000_f000", "cameras": {"front": "front.mp4"},
                       "video_frame": 0}}
    monkeypatch.delenv("TRTMC_ROBOT_MODEL_DIR", raising=False)
    with pytest.raises(BenchmarkError, match="set TRTMC_ROBOT_MODEL_DIR"):
        resolve_task_case(TASK, case, root)
    monkeypatch.setenv("TRTMC_ROBOT_MODEL_DIR", str(staged))
    image = resolve_task_case(TASK, case, root).request["images"][0]
    assert image["name"] == "front"
    assert image["image_path"] == {"prepare": {"kind": "video_frame",
                                               "spec": {"source": str(staged / "front.mp4"), "index": 0}}}
    case["inputs"]["video_frame"] = -1
    with pytest.raises(BenchmarkError, match="video_frame"):
        resolve_task_case(TASK, case, root)


def test_noise_shape_draws_the_seeded_noise_or_keeps_the_prefix_rows(tmp_path):
    _frame(tmp_path)
    (tmp_path / "data/recorded_observation/ep0000_f000/image.png").write_bytes(b"fixture")
    base = {"frame": "data/recorded_observation/ep0000_f000"}
    seeded = resolve_task_case(TASK, {"inputs": {**base, "noise_seed": 7, "noise_shape": [3, 4]}}, tmp_path)
    expected = np.random.default_rng(7).standard_normal((3, 4), dtype=np.float32).ravel().tolist()
    assert seeded.request["noise"] == expected
    array("f", range(12)).tofile(open(tmp_path / "draw.f32", "wb"))
    prefix = {**base, "noise": "draw.f32", "noise_prefix_rows": 2, "noise_shape": [2, 3]}
    assert resolve_task_case(TASK, {"inputs": prefix}, tmp_path).request["noise"] == [0, 1, 2, 3, 4, 5]
    for inputs, message in [
        ({**prefix, "noise_prefix_rows": 3}, "noise_prefix_rows must match"),
        ({**prefix, "noise_prefix_rows": None, "noise_shape": [2, 3]}, "noise has 12 values"),
        ({**prefix, "noise_prefix_rows": 5, "noise_shape": [5, 3]}, "noise has 12 values"),
        ({**prefix, "noise_seed": 1}, "not both"),
        ({**base, "noise_shape": [2]}, "noise_shape must be"),
        ({**base, "noise_shape": [2, 3]}, "needs noise or noise_seed"),
    ]:
        inputs = {key: value for key, value in inputs.items() if value is not None}
        with pytest.raises(BenchmarkError, match=message):
            resolve_task_case(TASK, {"inputs": inputs}, tmp_path)


def test_video_frame_recipe_writes_the_selected_frame(tmp_path):
    av = pytest.importorskip("av")
    from PIL import Image

    clip = tmp_path / "clip.mp4"
    with av.open(str(clip), "w") as container:
        stream = container.add_stream("mpeg4", rate=5)
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt = 32, 16, "yuv420p"
        for value in (0, 200):
            pixels = np.full((16, 32, 3), value, dtype=np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    request = {"image_path": {"prepare": {"kind": "video_frame", "spec": {"source": str(clip), "index": 1}}}}
    materialize(request, tmp_path)
    with Image.open(request["image_path"]) as image:
        assert image.size == (32, 16) and image.mode == "RGB"
        assert abs(np.asarray(image).astype(int).mean() - 200) < 8
    request = {"image_path": {"prepare": {"kind": "video_frame", "spec": {"source": str(clip), "index": 2}}}}
    with pytest.raises(BenchmarkError, match="has no frame 2"):
        materialize(request, tmp_path)


def test_max_warmup_caps_the_requested_warmup_calls(tmp_path):
    catalog = ManifestCatalog(REPO / "families")
    model = catalog.resolve("diffusiongemma-26b-a4b-fp32-512")
    case = resolve_case(model, tmp_path / "model.bundle", overrides={"measurement.warmup": 5})
    assert case.measurement.warmup == 0
    uncapped = resolve_case(catalog.resolve("sam2-public-core-l0"), tmp_path / "model.bundle",
                            overrides={"measurement.warmup": 5})
    assert uncapped.measurement.warmup == 5


def test_max_warmup_must_be_a_nonnegative_integer(tmp_path):
    from trtmc_benchmark.catalog import _cap_warmup

    case = resolve_case(ManifestCatalog(REPO / "families").resolve("sam2-public-core-l0"), tmp_path / "m.bundle")
    assert _cap_warmup(case, {"inputs": {"max_warmup": 3}}).measurement.warmup == case.measurement.warmup
    for value in (-1, 1.5, True):
        with pytest.raises(BenchmarkError, match="max_warmup"):
            _cap_warmup(case, {"inputs": {"max_warmup": value}})


def test_touched_family_cases_resolve_to_requests(tmp_path, monkeypatch):
    catalog = ManifestCatalog(REPO / "families")
    sam2 = resolve_case(catalog.resolve("sam2-public-core-l0-fp16"), tmp_path / "m.bundle")
    assert sam2.request["num_frames"] == 5 and is_recipe(sam2.request["image_path"])
    assert sam2.request["image_path"]["prepare"]["spec"]["size"] == [1088, 1280]
    libero = resolve_case(catalog.resolve("pi05-openpi-libero-fp16"), tmp_path / "m.bundle")
    assert len(libero.request["noise"]) == 10 * 32
    staged = tmp_path / "staged"
    staged.mkdir()
    for name in ("pi05_droid_exterior.mp4", "pi05_droid_wrist.mp4"):
        (staged / name).write_bytes(b"clip")
    monkeypatch.setenv("TRTMC_LEROBOT_PI05_MODEL_DIR", str(staged))
    droid = resolve_case(catalog.resolve("pi05-openpi-droid-fp16"), tmp_path / "m.bundle")
    assert len(droid.request["noise"]) == 15 * 32
    assert [image["image_path"]["prepare"]["kind"] for image in droid.request["images"]] == ["video_frame"] * 2
