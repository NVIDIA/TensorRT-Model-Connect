# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from families.pp_ocrv5_server_det.tests.test_e2e import (
    FAMILY,
    _comparison,
    _draw_input,
    _reference,
    test_explicit_testcase_matches_a_collected_case as validate_selection,
)


def test_reference_checks_detect_geometry_score_and_count_errors():
    boxes = [
        {"box": [20, 10 + i * 30, 100, 30 + i * 30], "label": 0, "score": 0.9} for i in range(3)
    ]
    assert all(check["passed"] for check in _comparison(boxes, boxes))
    shifted = {**boxes[0], "box": [20, 15, 100, 35], "score": 0.88}
    errors = {
        check["name"] for check in _comparison([shifted, *boxes[1:]], boxes) if not check["passed"]
    }
    assert errors == {"box_0_iou", "box_0_score_error"}
    assert not _comparison(boxes[:-1], boxes)[0]["passed"]
    assert {
        check["name"] for check in _comparison(boxes[:-1], boxes[:-1]) if not check["passed"]
    } == {"detected_text_regions"}

    extra = {**boxes[0], "box": [110, 10, 140, 30]}
    assert {
        check["name"] for check in _comparison([*boxes, extra], boxes) if not check["passed"]
    } == {"detection_count"}


def test_fp16_bounds_allow_small_edge_moves_but_not_shifts():
    reference = [
        {"box": [20, 10 + i * 60, 100, 50 + i * 60], "label": 0, "score": 0.9} for i in range(3)
    ]
    moved = {**reference[0], "box": [20, 12, 100, 49], "score": 0.94}
    shifted = {**reference[0], "box": [20, 15, 100, 55]}
    native = [moved, *reference[1:]]
    assert all(check["passed"] for check in _comparison(native, reference, "fp16"))
    assert {
        check["name"] for check in _comparison(native, reference, "fp32") if not check["passed"]
    } == {"box_0_iou", "box_0_score_error"}
    assert {
        check["name"]
        for check in _comparison([shifted, *reference[1:]], reference, "fp16")
        if not check["passed"]
    } == {"box_0_iou"}


def test_ambiguous_boxes_match_in_either_detection_order():
    def box(start, score=0.9):
        return {"box": [start, 10, start + 100, 30], "label": 0, "score": score}

    reference = [box(20), box(23), box(180)]
    native = [box(21), box(19), box(180)]
    for order in (native, native[::-1]):
        assert all(check["passed"] for check in _comparison(order, reference))


def test_matching_uses_confidence_as_well_as_geometry():
    def box(start, score):
        return {"box": [start, 10, start + 100, 30], "label": 0, "score": score}

    reference = [box(20, 0.8), box(21, 0.9), box(180, 0.85)]
    native = [box(20, 0.9), box(21, 0.8), box(180, 0.85)]
    assert all(check["passed"] for check in _comparison(native, reference))


def test_model_filter_cannot_hide_a_misspelled_case():
    found = "pp-ocrv5-server-det-landscape"
    other = "another-family-case"
    missing = "pp-ocrv5-server-det-portait"
    options = {
        "--e2e-model": [FAMILY, "another_family"],
        "--e2e-testcase": [found, other, missing],
        "--e2e-models-file": None,
    }
    request = SimpleNamespace(
        config=SimpleNamespace(getoption=options.get),
        session=SimpleNamespace(
            items=[
                SimpleNamespace(
                    originalname="test_e2e",
                    callspec=SimpleNamespace(params={"case_name": name}),
                )
                for name in (found, other)
            ]
        ),
    )
    with pytest.raises(AssertionError, match=missing):
        validate_selection(request)
    options["--e2e-testcase"].remove(missing)
    validate_selection(request)
    options["--e2e-model"] = ["another_family"]
    options["--e2e-testcase"] = ["another-family-case"]
    request.session.items.pop()
    validate_selection(request)


@pytest.mark.parametrize("accepts_size", [False, True])
def test_input_generator_scales_bitmap_fonts(monkeypatch, tmp_path, accepts_size):
    from PIL import FontFile, Image, ImageFont, ImageOps

    font_file = FontFile.FontFile()
    glyph = Image.new("1", (6, 8), 1)
    cell = (0, 0, 6, 8)
    for char in "A E H N O R S T W".split():
        font_file.glyph[ord(char)] = ((6, 0), cell, cell, glyph)
    bitmap_path = tmp_path / "bitmap.pil"
    font_file.save(str(bitmap_path))
    bitmap = ImageFont.load(bitmap_path)
    if accepts_size:
        monkeypatch.setattr(ImageFont, "load_default", lambda *, size: bitmap)
    else:
        monkeypatch.setattr(ImageFont, "load_default", lambda: bitmap)
    image = tmp_path / "input.png"
    size, _ = _draw_input(image, "strip")
    with Image.open(image) as rendered:
        assert rendered.size == size
        ink = ImageOps.invert(rendered.convert("L")).getbbox()
        assert ink is not None
        left, top, _, bottom = ink
        assert 54 <= left < 62
        assert bottom - top >= 24


def test_reference_runner_lives_in_wheel_excluded_directory(monkeypatch, tmp_path):
    from families.pp_ocrv5_server_det.tests import test_e2e as e2e

    def run(command, **kwargs):
        path = command[1]
        assert path.parent.name == "reference"
        assert path.is_file()
        tmp_path.joinpath("boxes.json").write_text("[]", encoding="utf-8")
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(e2e, "prepared_python", lambda *args: "python")
    monkeypatch.setattr(e2e.subprocess, "run", run)
    assert _reference(tmp_path, tmp_path / "input.png", tmp_path / "boxes.json") == []
