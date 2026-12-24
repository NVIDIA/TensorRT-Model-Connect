# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from families.donut.model import _Graph


def test_rejects_new_unmapped_tensors():
    graph = _Graph(None, None, {
        "position": np.zeros((2, 2), dtype=np.int64),
        "classifier": np.ones(2, dtype=np.float32),
        "final_layernorm": np.ones(2, dtype=np.float32),
    })
    graph.weight("position", (2, 2), dtype=np.int64)
    graph.weight("classifier", (2,))
    with pytest.raises(ValueError, match="final_layernorm"):
        graph.validate_complete()


def test_build_declares_cli_image_decode_budget(monkeypatch, tmp_path):
    from unittest.mock import Mock

    from tensorrt_model_connect import BuildRequest

    from families.donut import model

    monkeypatch.setattr(model.config, "read_labels", lambda _: ["1040"])
    monkeypatch.setattr(model, "load_file", lambda _: {})
    monkeypatch.setattr(model, "_build_engine", lambda *_: b"plan")
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "donut.bundle",
        family="donut",
        task="image_to_class_scores",
        precision="fp32",
    )
    writer = Mock()

    model.build(request, writer)

    writer.add_json.assert_any_call(
        "image_input_limits.json",
        {"max_decoded_pixels": 32 * 1024 * 1024, "max_decode_bytes": 512 * 1024 * 1024},
    )


def test_other_precisions_are_refused():
    from families.donut import model

    with pytest.raises(ValueError, match="fp16 or fp32"):
        model._build_engine({}, False, "bf16")


def test_fp16_constants_are_checked_for_overflow():
    from types import SimpleNamespace

    network = SimpleNamespace(add_constant=lambda shape, weights: SimpleNamespace(get_output=lambda _: weights))
    graph = _Graph(SimpleNamespace(Weights=lambda data: data), network, {}, np.float16)
    assert graph.constant(np.float32([1.5])).dtype == np.float16
    assert graph.constant(np.float32([1.5]), np.float32).dtype == np.float32
    assert graph.constant(np.int32([7])).dtype == np.int32
    with pytest.raises(ValueError, match="overflows float16"):
        graph.constant(np.float32([70000.0]))
