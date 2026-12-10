# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native classification parity against the pinned Transformers MobileNetV1 checkpoint."""

import json
import math
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence

FAMILY = "mobilenet_v1"
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads(
    (TEST_ROOT / "manifests" / "mobilenet-v1-0.75-192.json").read_text(encoding="utf-8")
)
CASE = MANIFEST["testcases"][0]
# One lossless vehicle PNG and 1,001 logits at the pinned checkpoint: replacing
# TensorFlow asymmetric SAME padding with symmetric padding gives max abs 4.7553
# and cosine 0.913422 against the unmodified CPU reference, while float64-folded
# FP32 matches within 2.1e-5 max abs and cosine > 0.99999999.
MAX_ABSOLUTE_ERROR = 1e-3
MIN_COSINE = 0.99999


def _values(config, option):
    return {
        value.strip()
        for raw in config.getoption(option) or []
        for value in raw.split(",")
        if value.strip()
    }


def _selected_case_names(selected_models, selected_cases):
    name = CASE["name"]
    if selected_models and not {MANIFEST["family"], MANIFEST["name"]} & selected_models:
        return []
    if selected_cases and name not in selected_cases:
        if selected_models:
            raise pytest.UsageError("MobileNetV1 selection matches none of its testcases")
        return []
    return [name]


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    selected_models = _values(config, "--e2e-model")
    selected_cases = _values(config, "--e2e-testcase")
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        selected_models.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    cases = _selected_case_names(selected_models, selected_cases)
    if not (selected_models or selected_cases):
        cases = [
            pytest.param(name, marks=pytest.mark.skip(reason="select an explicit E2E case"))
            for name in cases
        ]
    elif not cases:
        cases = [pytest.param(None, id="other-family-selection")]
    metafunc.parametrize("case_name", cases)


def _required_path(value: str | None, label: str) -> Path:
    assert value, f"selected {FAMILY} E2E requires {label}"
    path = Path(value)
    assert path.exists(), f"selected {FAMILY} E2E {label} does not exist: {path}"
    return path


def _model_dir() -> Path:
    explicit = os.environ.get("TRTMC_MOBILENET_V1_MODEL_DIR")
    if explicit:
        return _required_path(explicit, "TRTMC_MOBILENET_V1_MODEL_DIR")
    from huggingface_hub import snapshot_download

    try:
        snapshot = snapshot_download(
            repo_id=MANIFEST["hf_id"],
            revision=MANIFEST["hf_revision"],
            local_files_only=True,
        )
    except Exception as error:
        raise AssertionError(
            f"selected {FAMILY} E2E requires the exact cached checkpoint "
            f"{MANIFEST['hf_id']}@{MANIFEST['hf_revision']}"
        ) from error
    return Path(snapshot)


def _reference(model_dir: Path, image_path: Path):
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, MobileNetV1ForImageClassification

    processor = AutoImageProcessor.from_pretrained(model_dir, use_fast=False, local_files_only=True)
    model = MobileNetV1ForImageClassification.from_pretrained(
        model_dir,
        local_files_only=True,
    ).eval()
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(min(8, prev_threads))
    try:
        with Image.open(image_path) as image, torch.inference_mode():
            pixels = processor(images=image.convert("RGB"), return_tensors="pt")
            logits = model(**pixels).logits[0].numpy()
    finally:
        torch.set_num_threads(prev_threads)
    labels = [model.config.id2label[index] for index in range(len(logits))]
    return logits, labels


def _logit_cosine(scores: np.ndarray, reference: np.ndarray) -> float:
    scores_f64 = scores.astype(np.float64)
    reference_f64 = reference.astype(np.float64)
    scale = np.linalg.norm(scores_f64) * np.linalg.norm(reference_f64)
    assert scale > 0.0, "cosine requires nonzero logit vectors"
    return float(np.clip(np.dot(scores_f64, reference_f64) / scale, -1.0, 1.0))


def _record_comparison(
    tmp_path: Path, scores, expected, native_label: str, labels, top: int, checks
):
    native_path = tmp_path / "native-logits.npy"
    reference_path = tmp_path / "reference-logits.npy"
    np.save(native_path, scores)
    np.save(reference_path, expected)
    record_evidence("native", {"label": native_label, "top_class": top, "logits": scores})
    ref_top = int(expected.argmax())
    record_evidence(
        "reference",
        {
            "label": labels[ref_top],
            "top_class": ref_top,
            "logits": expected,
        },
    )
    record_evidence(
        "reference_comparison",
        {
            "label": "Transformers MobileNetV1 FP32 logits",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": [
                {
                    "name": name,
                    "label": label,
                    "scope": scope,
                    "actual": actual,
                    "operator": operator,
                    "expected": limit,
                    "passed": passed,
                }
                for name, label, scope, actual, operator, limit, passed in checks
            ],
        },
    )


def _assert_sdk_consumers(
    runtime_root: Path,
    bundle: Path,
    image_path: Path,
    cli_scores: np.ndarray,
    expected_labels: list[str],
    expected_vocab: str,
    tmp_path: Path,
) -> tuple[dict[str, float], bool]:
    from PIL import Image

    native_build = _required_path(
        os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR"
    )
    with Image.open(image_path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / np.float32(255.0)
    raw_image = tmp_path / "sdk-input.rgb.f32"
    rgb.tofile(raw_image)

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(
        value for value in (str(runtime_root), env.get("LD_LIBRARY_PATH", "")) if value
    )
    outputs = []
    sdk_diffs: dict[str, float] = {}
    for language in ("c", "cpp"):
        consumer = native_build / f"test_{FAMILY}_sdk_{language}"
        assert consumer.is_file(), f"build the family-owned SDK consumer: {consumer.name}"
        completed = subprocess.run(
            [
                str(consumer),
                str(bundle),
                str(runtime_root),
                str(raw_image),
                str(rgb.shape[0]),
                str(rgb.shape[1]),
            ],
            check=True,
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
        )
        payloads = [
            json.loads(line) for line in completed.stdout.splitlines() if line.startswith("{")
        ]
        assert len(payloads) == 1, f"SDK {language} consumer must return one result"
        actual = payloads[0]
        record_evidence(f"sdk_{language}", actual)
        assert actual["task"] == "image_to_class_scores"
        assert actual["kind"] == "logit" and actual["score_kind"] == 1
        assert actual["score_count"] == len(actual["scores"]) == len(expected_labels)
        assert all(math.isfinite(value) for value in actual["scores"])
        assert actual["labels"] == expected_labels
        assert actual["vocabulary_id"] == expected_vocab
        sdk_scores = np.asarray(actual["scores"], dtype=np.float32)
        sdk_diffs[language] = float(np.max(np.abs(sdk_scores - cli_scores)))
        outputs.append(actual)
    return sdk_diffs, outputs[0] == outputs[1]


@pytest.mark.gpu
def test_e2e(case_name, tmp_path):
    if case_name is None:
        pytest.skip("the E2E selection matches a different family")
    assert case_name == CASE["name"]

    binary = _required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    runtime_root = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    model_dir = _model_dir()
    bundle = tmp_path / MANIFEST["bundle"]
    path = TEST_ROOT / CASE["test_image"]
    assert path.is_file(), f"test image does not exist: {path}"
    record_evidence("inputs", {"image": path})

    expected, labels = _reference(model_dir, path)
    build(
        BuildRequest(
            model_dir=model_dir,
            output_path=bundle,
            family=MANIFEST["family"],
            task=MANIFEST["task"],
            precision=MANIFEST["precision"],
            tensor_parallel_size=MANIFEST["tensor_parallel_size"],
        )
    )
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(
        value for value in (str(runtime_root), env.get("LD_LIBRARY_PATH", "")) if value
    )
    result = subprocess.run(
        [
            str(binary),
            "classify",
            str(bundle),
            "--runtime-root",
            str(runtime_root),
            "--task",
            MANIFEST["task"],
            "--image",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    record_evidence(
        "native_process",
        {
            "argv": result.args,
            "stdout": result.stdout,
            "stderr": result.stderr,
        },
    )
    payload = json.loads(result.stdout)
    assert payload["score_kind"] == "logit"
    scores = np.asarray(payload["scores"], dtype=np.float32)
    assert scores.shape == expected.shape == (1001,)
    assert np.isfinite(scores).all() and np.isfinite(expected).all()

    sdk_diffs, sdk_pair_equal = _assert_sdk_consumers(
        runtime_root, bundle, path, scores, labels, "mobilenet_v1", tmp_path
    )

    error = float(np.max(np.abs(scores - expected)))
    cosine = _logit_cosine(scores, expected)
    top, ref_top = int(scores.argmax()), int(expected.argmax())
    payload_labels = payload.get("labels")
    payload_vocab = payload.get("vocabulary_id")
    payload_top_class = payload.get("top_class")
    payload_top_score = payload.get("top_score")
    top_score_ok = (
        type(payload_top_score) in (int, float)
        and math.isfinite(float(payload_top_score))
        and math.isclose(float(payload_top_score), float(scores[top]), rel_tol=1e-6, abs_tol=1e-6)
    )
    checks = [
        (
            "max_absolute_logit_error",
            "Max absolute logit error",
            "independent_reference",
            error,
            "<=",
            MAX_ABSOLUTE_ERROR,
            error <= MAX_ABSOLUTE_ERROR,
        ),
        (
            "logit_cosine",
            "Logit cosine similarity",
            "independent_reference",
            cosine,
            ">=",
            MIN_COSINE,
            cosine >= MIN_COSINE,
        ),
        (
            "top_class",
            "Top-1 predicted class",
            "independent_reference",
            top,
            "==",
            ref_top,
            top == ref_top,
        ),
        (
            "cli_top_class_match",
            "CLI reported top_class matches argmax",
            "contract",
            type(payload_top_class) is int and payload_top_class == top,
            "==",
            True,
            type(payload_top_class) is int and payload_top_class == top,
        ),
        (
            "cli_top_score_match",
            "CLI reported top_score matches max logit",
            "contract",
            top_score_ok,
            "==",
            True,
            top_score_ok,
        ),
        (
            "labels_match",
            "Checkpoint label vocabulary match",
            "contract",
            payload_labels == labels,
            "==",
            True,
            payload_labels == labels,
        ),
        (
            "vocabulary_match",
            "Vocabulary identifier match",
            "contract",
            payload_vocab == "mobilenet_v1",
            "==",
            True,
            payload_vocab == "mobilenet_v1",
        ),
        (
            "sdk_c_max_diff",
            "C SDK vs CLI max logit diff",
            "contract",
            sdk_diffs["c"],
            "<=",
            0.0,
            sdk_diffs["c"] == 0.0,
        ),
        (
            "sdk_cpp_max_diff",
            "C++ SDK vs CLI max logit diff",
            "contract",
            sdk_diffs["cpp"],
            "<=",
            0.0,
            sdk_diffs["cpp"] == 0.0,
        ),
        (
            "sdk_pair_equal",
            "C and C++ SDK outputs match",
            "contract",
            sdk_pair_equal,
            "==",
            True,
            sdk_pair_equal,
        ),
    ]
    native_label = (
        payload_labels[top]
        if isinstance(payload_labels, list) and top < len(payload_labels)
        else ""
    )
    _record_comparison(tmp_path, scores, expected, native_label, labels, top, checks)
    assert all(check[-1] for check in checks), checks
    print(
        f"MobileNetV1 FP32: max absolute logit error {error:.6g}, cosine {cosine:.8f}, "
        f"top class {top} ({labels[top]})"
    )
