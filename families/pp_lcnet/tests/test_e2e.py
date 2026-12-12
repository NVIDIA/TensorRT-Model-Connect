# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the public classification Task against independent CPU logits."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import resolve_model
from tools.e2e_evidence import record_evidence

from .fixtures import ROTATIONS, document_image

_TEST_ROOT = Path(__file__).parent
_MANIFEST = json.loads(
    (_TEST_ROOT / "manifests" / "pp-lcnet-x1-doc-ori.json").read_text(encoding="utf-8")
)
_UPRIGHT = _MANIFEST["name"]
_CASES = {f"{_UPRIGHT}-{orientation}": orientation for orientation in ROTATIONS}
_LABELS = ["0", "90", "180", "270"]
_EXPECTED_TOP = {"upright": 0, "clockwise": 1, "upside-down": 2, "counterclockwise": 3}
# Four TensorRT 11.5.0.63 runs on one Blackwell GPU differ from the CPU reference by at most 8.22e-5.
# The same four reference inputs with inference dropout scaling omitted differ by 0.65 to 0.69.
_MAX_LOGIT_ERROR = 0.0015


def _options(config, flag):
    return {
        name.strip()
        for value in config.getoption(flag)
        for name in value.split(",")
        if name.strip()
    }


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    models = _options(config, "--e2e-model")
    cases = _options(config, "--e2e-testcase")
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        models.update(Path(models_file).read_text(encoding="utf-8").split())
    own_family = {_MANIFEST["family"], _MANIFEST["name"]}
    if models and not models.intersection(own_family):
        selected = []
    elif not (models or cases):
        selected = [pytest.param(None, marks=pytest.mark.skip(reason="select an E2E case"))]
    else:
        selected = [name for name in _CASES if not cases or name in cases]
        if models and not selected:
            raise pytest.UsageError("PP-LCNet selection matches no testcase")
        if not selected:
            selected = [pytest.param(None, id="other-family-selection")]
    metafunc.parametrize("case_name", selected)


def _check_requested_cases(request):
    requested = _options(request.config, "--e2e-testcase")
    if requested:
        collected = {
            item.callspec.params["case_name"]
            for item in request.session.items
            if getattr(item, "originalname", "").endswith("e2e")
            and hasattr(item, "callspec")
            and "case_name" in item.callspec.params
        }
        if missing := requested - collected:
            pytest.fail(f"Unknown E2E testcase selection: {', '.join(sorted(missing))}")


@pytest.fixture(scope="module")
def native_bundle(tmp_path_factory):
    model_dir = resolve_model(_MANIFEST["hf_id"], _MANIFEST["hf_revision"])
    output = tmp_path_factory.mktemp("pp-lcnet-bundle") / _MANIFEST["bundle"]
    build(
        BuildRequest(
            model_dir=model_dir,
            output_path=output,
            family=_MANIFEST["family"],
            task=_MANIFEST["task"],
            precision=_MANIFEST["precision"],
            tensor_parallel_size=_MANIFEST["tensor_parallel_size"],
        )
    )
    return output


@pytest.mark.gpu
def test_orientation_e2e(case_name, request, tmp_path):
    _check_requested_cases(request)
    if case_name is None:
        pytest.skip("selected testcase belongs to another family")
    bundle = request.getfixturevalue("native_bundle")
    orientation = _CASES[case_name]
    image = tmp_path / f"{orientation}.png"
    document_image(orientation).save(image)
    record_evidence("inputs", {"image": image, "orientation": orientation})
    payload = _run_classification(bundle, image)
    assert payload["score_kind"] == "logit"
    assert payload["labels"] == _LABELS
    assert payload["vocabulary_id"] == _MANIFEST["hf_id"]
    native = np.asarray(payload["scores"], dtype=np.float32)
    reference = _reference_logits(orientation)
    assert native.shape == reference.shape == (4,)
    assert np.isfinite(native).all() and np.isfinite(reference).all()
    _check_logits(tmp_path, native, reference, _EXPECTED_TOP[orientation])


def _run_classification(bundle, image):
    process = subprocess.run(
        [
            os.environ["TRTMC_BINARY"],
            "classify",
            str(bundle),
            "--runtime-root",
            os.environ["TRTMC_RUNTIME_ROOT"],
            "--task",
            _MANIFEST["task"],
            "--image",
            str(image),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    return json.loads(process.stdout)


def _reference_logits(orientation):
    stored = json.loads((_TEST_ROOT / "data" / "reference_logits.json").read_text(encoding="utf-8"))
    assert stored["hf_revision"] == _MANIFEST["hf_revision"]
    return np.asarray(stored["logits"][orientation], dtype=np.float32)


def _check_logits(tmp_path, native, reference, expected_top):
    native_top, reference_top = int(native.argmax()), int(reference.argmax())
    error = float(np.max(np.abs(native - reference)))
    native_path = tmp_path / "native-logits.npy"
    reference_path = tmp_path / "reference-logits.npy"
    np.save(native_path, native)
    np.save(reference_path, reference)
    record_evidence(
        "native", {"top_class": native_top, "label": _LABELS[native_top], "logits": native}
    )
    record_evidence(
        "reference",
        {"top_class": reference_top, "label": _LABELS[reference_top], "logits": reference},
    )
    record_evidence(
        "reference_comparison",
        {
            "label": "Transformers PP-LCNet CPU logits",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": [
                _comparison(
                    "top_class", native_top, "==", reference_top, native_top == reference_top
                ),
                _comparison(
                    "native_orientation",
                    native_top,
                    "==",
                    expected_top,
                    native_top == expected_top,
                    scope="contract",
                ),
                _comparison(
                    "reference_orientation",
                    reference_top,
                    "==",
                    expected_top,
                    reference_top == expected_top,
                    scope="contract",
                ),
                _comparison(
                    "max_logit_error", error, "<=", _MAX_LOGIT_ERROR, error <= _MAX_LOGIT_ERROR
                ),
            ],
        },
    )
    assert native_top == reference_top == expected_top
    assert error <= _MAX_LOGIT_ERROR


def _comparison(name, actual, operator, expected, passed, *, scope="independent_reference"):
    return {
        "name": name,
        "label": name,
        "scope": scope,
        "actual": actual,
        "operator": operator,
        "expected": expected,
        "passed": passed,
    }
