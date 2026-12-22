# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import torch

from trtmc_perf_serving.backends.base import BackendError
from trtmc_perf_serving.backends.reference.common import ReferenceSpec

REPO = Path(__file__).resolve().parents[3]


def _load_module(rel_path: str):
    spec_obj = importlib.util.spec_from_file_location(rel_path.replace("/", "_"), REPO / rel_path)
    assert spec_obj and spec_obj.loader
    module = importlib.util.module_from_spec(spec_obj)
    spec_obj.loader.exec_module(module)
    return module


def _load_adapter(rel_path: str):
    return _load_module(rel_path).Adapter


def _host():
    img = SimpleNamespace(height=100, width=200)
    return SimpleNamespace(
        Error=BackendError,
        maybe_compile=lambda model, spec: model,
        required=lambda req, key: req[key],
        load_image=lambda path: img,
        timed=lambda fn: (fn(), 3.0),
        tensor_observation=lambda tensor, base: {"shape": list(tensor.shape)},
        invocation=lambda obs, ms: SimpleNamespace(observation=obs, model_call_ms=ms),
    )


def _spec(operation: str, task: str) -> ReferenceSpec:
    return ReferenceSpec(
        model="fake/model",
        operation=operation,
        task=task,
        mode="eager",
        precision="fp32",
        device="cpu",
    )


def test_paddle_detection_adapters_format_xyxy_boxes_and_postprocess_thresholds(monkeypatch, tmp_path):
    seen_kwargs: list[dict] = []

    class _FakeDocV2Proc:
        def __call__(self, *, images, return_tensors):
            return {"pixel_values": torch.zeros((1, 3, 800, 800))}

        def post_process_object_detection(self, outputs, **kwargs):
            seen_kwargs.append(kwargs)
            return [{
                "boxes": torch.tensor([[10.0, 20.0, 50.0, 80.0]]),
                "scores": torch.tensor([0.92]),
                "labels": torch.tensor([4]),
            }]

    class _FakeOcrDetProc:
        def __call__(self, *, images, return_tensors):
            return {"pixel_values": torch.zeros((1, 3, 640, 640)), "target_sizes": torch.tensor([[100, 200]])}

        def post_process_object_detection(self, outputs, **kwargs):
            seen_kwargs.append(kwargs)
            return [{
                "boxes": torch.tensor([[[10.0, 20.0], [50.0, 20.0], [50.0, 60.0], [10.0, 60.0]]]),
                "scores": torch.tensor([0.88]),
                "labels": torch.tensor([0]),
            }]

    class _FakeModel:
        def eval(self):
            return self

        def __call__(self, **kwargs):
            return SimpleNamespace()

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            __version__="5.20.0",
            PPDocLayoutV2ImageProcessor=SimpleNamespace(from_pretrained=lambda *a, **k: _FakeDocV2Proc()),
            PPDocLayoutV2ForObjectDetection=SimpleNamespace(from_pretrained=lambda *a, **k: _FakeModel()),
            PPOCRV5ServerDetImageProcessor=SimpleNamespace(from_pretrained=lambda *a, **k: _FakeOcrDetProc()),
            PPOCRV5ServerDetForObjectDetection=SimpleNamespace(from_pretrained=lambda *a, **k: _FakeModel()),
            PPOCRV6MediumDetForObjectDetection=SimpleNamespace(from_pretrained=lambda *a, **k: _FakeModel()),
            PPOCRV6SmallDetForObjectDetection=SimpleNamespace(from_pretrained=lambda *a, **k: _FakeModel()),
        ),
    )

    for rel, expected_box in (
        ("families/pp_doclayout_v2/reference/adapter.py", [10.0, 20.0, 50.0, 80.0]),
        ("families/pp_ocrv5_server_det/reference/adapter.py", [10.0, 20.0, 50.0, 60.0]),
        ("families/pp_ocrv6_medium_det/reference/adapter.py", [10.0, 20.0, 50.0, 60.0]),
        ("families/pp_ocrv6_small_det/reference/adapter.py", [10.0, 20.0, 50.0, 60.0]),
    ):
        adp = _load_adapter(rel)(_spec("detect", "image_to_boxes"), _host())
        out = adp.invoke({"image_path": str(tmp_path / "img.png")}, tmp_path)
        assert out.observation["boxes"] == expected_box
        assert out.observation["detections"] == 1

    assert seen_kwargs[2]["box_threshold"] == 0.45
    assert seen_kwargs[3]["box_threshold"] == 0.4


def test_slanext_and_shieldgemma2_adapters_and_validators(monkeypatch, tmp_path):
    check_box_parity = _load_module("families/pp_doclayout_v2/reference/validation.py").check_box_parity
    check_table_structure_parity = _load_module("families/slanext/reference/validation.py").check_table_structure_parity
    check_policy_probabilities = _load_module("families/shieldgemma2/reference/validation.py").check_policy_probabilities
    class _FakeSlaProc:
        def __call__(self, *, images, return_tensors):
            return {"pixel_values": torch.zeros((1, 3, 512, 512))}

        def post_process_table_recognition(self, out):
            return {"structure": ["<table>", "<tr>", "<td>", "</td>", "</tr>", "</table>"]}

    class _FakeSlaModel:
        def eval(self):
            return self

        def __call__(self, **kwargs):
            logits = torch.zeros((1, 3, 5))
            logits[0, 0, 1] = 4.0
            logits[0, 1, 2] = 4.0
            logits[0, 2, 3] = 4.0
            return SimpleNamespace(last_hidden_state=logits)

    class _FakeSgProc:
        policy_definitions = {"dangerous": "d", "sexual": "s", "violence": "v"}

        def __call__(self, *, images, policies, return_tensors):
            return {"input_ids": torch.tensor([[1, 2]]), "pixel_values": torch.zeros((1, 3, 896, 896))}

    class _FakeSgModel:
        def __init__(self):
            emb = torch.nn.Parameter(torch.ones((4, 4)))
            self.model = SimpleNamespace(
                lm_head=SimpleNamespace(weight=None),
                model=SimpleNamespace(language_model=SimpleNamespace(embed_tokens=SimpleNamespace(weight=emb))),
            )

        def eval(self):
            return self

        def __call__(self, **kwargs):
            return SimpleNamespace(logits=torch.tensor([[0.0, 0.0]], dtype=torch.float32))

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            __version__="5.16.1",
            SLANeXtImageProcessor=SimpleNamespace(from_pretrained=lambda *a, **k: _FakeSlaProc()),
            SLANeXtForTableRecognition=SimpleNamespace(from_pretrained=lambda *a, **k: _FakeSlaModel()),
            AutoProcessor=SimpleNamespace(from_pretrained=lambda *a, **k: _FakeSgProc()),
            ShieldGemma2ForImageClassification=SimpleNamespace(from_pretrained=lambda *a, **k: _FakeSgModel()),
        ),
    )

    sla = _load_adapter("families/slanext/reference/adapter.py")(_spec("generate", "images_text_to_text"), _host())
    out = sla.invoke({"image_path": str(tmp_path / "t.png"), "prompt": ""}, tmp_path)
    assert out.observation["text"] == "<table><tr><td></td></tr></table>"
    assert out.observation["token_ids"] == [1, 2, 3]
    with pytest.raises(BackendError):
        sla.invoke({"image_path": str(tmp_path / "t.png"), "prompt": "not empty"}, tmp_path)

    ok, _ = check_table_structure_parity(
        {"text": "<table></table>", "token_ids": [1, 2]},
        {"text": "<table></table>", "token_ids": [1, 2]},
        {},
    )
    assert ok is True
    bad_text, _ = check_table_structure_parity({"text": "<table><td></td></table>"}, {"text": "<table></table>"}, {})
    assert bad_text is False
    bad_ids, _ = check_table_structure_parity(
        {"text": "<table></table>", "token_ids": [1, 3]},
        {"text": "<table></table>", "token_ids": [1, 2]},
        {},
    )
    assert bad_ids is False

    # Bipartite box matcher handles reordered identical-geometry boxes with distinct scores.
    cand_boxes = {"boxes": [0, 0, 10, 10, 0, 0, 10, 10], "scores": [0.90, 0.70], "class_ids": [0, 0]}
    ref_boxes = {"boxes": [0, 0, 10, 10, 0, 0, 10, 10], "scores": [0.70, 0.90], "class_ids": [0, 0]}
    assert check_box_parity(cand_boxes, ref_boxes, {"min_iou": 0.95, "max_score_diff": 0.015})[0] is True

    sg = _load_adapter("families/shieldgemma2/reference/adapter.py")(_spec("classify", "image_to_class_scores"), _host())
    assert sg.model.model.lm_head.weight is sg.model.model.model.language_model.embed_tokens.weight
    sg_out = sg.invoke({"image_path": str(tmp_path / "i.png")}, tmp_path)
    assert sg_out.observation["score_kind"] == "probability"
    assert sg_out.observation["scores"] == pytest.approx([0.5, 0.5, 0.5])
    subset = sg.invoke({"image_path": str(tmp_path / "i.png"), "policies": ["violence"]}, tmp_path)
    assert subset.observation["labels"] == ["violence"]
    assert len(subset.observation["scores"]) == 1

    assert check_policy_probabilities(
        {"scores": [0.1, 0.2, 0.3]}, {"scores": [0.11, 0.2, 0.3]}, {"max_abs_diff": 0.02, "max_log_odds_diff": 0.5}
    )[0] is True
    # Rejects safety decision flip across 0.5 even when abs diff <= 0.02.
    assert check_policy_probabilities(
        {"scores": [0.495]}, {"scores": [0.505]}, {"max_abs_diff": 0.02, "max_log_odds_diff": 0.5}
    )[0] is False
    # Rejects large log-odds drift near 0 even when abs diff <= 0.02.
    assert check_policy_probabilities(
        {"scores": [1e-7]}, {"scores": [0.01]}, {"max_abs_diff": 0.02, "max_log_odds_diff": 0.5}
    )[0] is False
