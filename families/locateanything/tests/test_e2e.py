# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct build, native-runtime, and official-reference E2E for locateanything."""

from __future__ import annotations

from tools.e2e_evidence import evidence_stage, record_evidence
import json
import os
import re
import shutil
import subprocess
from itertools import permutations
from math import hypot
from pathlib import Path
import numpy as np
import pytest
from tensorrt_model_connect import BuildRequest, build

from families.locateanything.tests.hf_reference import official_reference

FAMILY = "locateanything"
TASKS = frozenset({"images_text_to_text"})
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST_ROOT = TEST_ROOT / "manifests"
THRESHOLD_ROOT = TEST_ROOT / "thresholds"


def _case_index() -> dict[str, tuple[Path, dict, dict]]:
    result = {}
    for path in sorted(MANIFEST_ROOT.glob("*.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert manifest["family"] == FAMILY
        assert manifest["task"] in TASKS
        for case in manifest["testcases"]:
            name = str(case["name"])
            assert name not in result
            result[name] = (path, manifest, case)
    return result


CASES = _case_index()


def _selected_cases(config) -> tuple[list[str], bool]:
    model_filters = set()
    for raw in config.getoption("--e2e-model") or []:
        model_filters.update((item.strip() for item in str(raw).split(",") if item.strip()))
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        model_filters.update(
            (
                line.strip()
                for line in Path(models_file).read_text(encoding="utf-8").splitlines()
                if line.strip() and (not line.lstrip().startswith("#"))
            )
        )
    testcase_filters = set()
    for raw in config.getoption("--e2e-testcase") or []:
        testcase_filters.update((item.strip() for item in str(raw).split(",") if item.strip()))
    if not model_filters and (not testcase_filters):
        return (sorted(CASES), False)
    selected = []
    for name, (_, manifest, _) in CASES.items():
        model_match = (
            not model_filters
            or FAMILY in model_filters
            or name in model_filters
            or (manifest["name"] in model_filters)
        )
        testcase_match = not testcase_filters or name in testcase_filters
        if model_match and testcase_match:
            selected.append(name)
    return (sorted(selected), True)


def pytest_generate_tests(metafunc) -> None:
    if "case_name" in metafunc.fixturenames:
        names, enabled = _selected_cases(metafunc.config)
        parameters = names
        if not enabled:
            parameters = [
                pytest.param(
                    name,
                    marks=pytest.mark.skip(
                        reason="direct E2E requires one of the three explicit E2E selectors"
                    ),
                )
                for name in names
            ]
        metafunc.parametrize("case_name", parameters, ids=names)


def _required_path(value: str | None, label: str) -> Path:
    assert value, f"selected {FAMILY} E2E requires {label}"
    path = Path(value)
    assert path.exists(), f"selected {FAMILY} E2E {label} does not exist: {path}"
    return path


def _model_dir(manifest: dict) -> Path:
    explicit = os.environ.get(f"TRTMC_{FAMILY.upper()}_MODEL_DIR")
    if explicit:
        return _required_path(explicit, f"TRTMC_{FAMILY.upper()}_MODEL_DIR")
    from huggingface_hub import snapshot_download

    try:
        snapshot = snapshot_download(
            repo_id=manifest["hf_id"], revision=manifest.get("hf_revision"), local_files_only=True
        )
    except Exception as error:
        raise AssertionError(
            f"selected {FAMILY} E2E requires the exact cached checkpoint {manifest['hf_id']}"
        ) from error
    return Path(snapshot)


def _runtime(manifest: dict) -> tuple[Path, Path, Path]:
    runtime_root = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT").resolve()
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR") or runtime_root).resolve()
    helper = native_build / "test_locateanything_sdk"
    targets = [helper.name]
    if explicit := os.environ.get("TRTMC_BINARY"):
        binary = Path(explicit).resolve()
    elif native_build != runtime_root and (runtime_root / "trtmc").is_file():
        binary = runtime_root / "trtmc"
    else:
        binary = native_build / "trtmc"
        targets.append("trtmc")
    if (native_build / "CMakeCache.txt").is_file() and os.access(native_build, os.W_OK):
        subprocess.run(["cmake", "--build", str(native_build), "--target", *targets], check=True, timeout=1800)
    for executable in (binary, helper):
        assert executable.is_file() and os.access(executable, os.X_OK), f"missing executable: {executable}"
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file()
    assert (runtime_root / f"libtrtmc_model_{FAMILY}.so").is_file()
    import torch

    required_gpus = int(manifest["tensor_parallel_size"])
    assert torch.cuda.is_available(), f"selected {FAMILY} E2E requires CUDA"
    assert torch.cuda.device_count() >= required_gpus, (
        f"selected {FAMILY} E2E requires {required_gpus} GPUs, found {torch.cuda.device_count()}"
    )
    return binary, runtime_root, helper


def _build(model_dir: Path, bundle: Path, manifest: dict) -> None:
    build(
        BuildRequest(
            model_dir=model_dir,
            output_path=bundle,
            family=FAMILY,
            task=manifest["task"],
            precision=manifest["precision"],
            max_sequence_length=manifest.get("max_sequence_length"),
            image_height=manifest.get("image_height"),
            image_width=manifest.get("image_width"),
            video_num_frames=manifest.get("video_num_frames"),
            max_batch_size=int(manifest.get("max_batch_size", 1)),
            tensor_parallel_size=int(manifest["tensor_parallel_size"]),
            quantization=manifest.get("quantization"),
            fp32_layers=tuple((int(layer) for layer in manifest.get("fp32_layers", ()))),
        )
    )


def _run_json(
    binary: Path,
    runtime_root: Path,
    bundle: Path,
    manifest: dict,
    case: dict,
    command: str,
    *arguments: str,
) -> dict:
    invocation = [
        str(binary),
        command,
        str(bundle),
        "--runtime-root",
        str(runtime_root),
        *arguments,
    ]
    if int(manifest["tensor_parallel_size"]) > 1:
        mpirun = shutil.which("mpirun")
        assert mpirun, "selected multi-GPU E2E requires mpirun"
        invocation = [
            mpirun,
            "--tag-output",
            "-x",
            "LD_LIBRARY_PATH",
            "-x",
            "TRTMC_NCCL_RENDEZVOUS",
            "-np",
            str(manifest["tensor_parallel_size"]),
            *invocation,
        ]
    env = os.environ.copy()
    env["TRTMC_NCCL_RENDEZVOUS"] = str(bundle.with_suffix(".nccl-rendezvous"))
    env["LD_LIBRARY_PATH"] = ":".join(
        (value for value in (str(runtime_root), env.get("LD_LIBRARY_PATH", "")) if value)
    )
    completed = subprocess.run(
        invocation,
        check=True,
        capture_output=True,
        text=True,
        env=env,
        timeout=int(case.get("runtime_timeout_s", 3600)),
    )
    record_evidence(
        "native_process",
        {"argv": completed.args, "stdout": completed.stdout, "stderr": completed.stderr},
    )
    payloads = []
    for line in completed.stdout.splitlines():
        start = line.find("{")
        if start >= 0:
            try:
                payloads.append(json.loads(line[start:]))
            except json.JSONDecodeError:
                pass
    assert payloads, f"native {command} returned no JSON: {completed.stdout[-1000:]}"
    assert all((payload == payloads[0] for payload in payloads))
    return payloads[0]


def _thresholds(case_name: str) -> dict:
    path = THRESHOLD_ROOT / f"{case_name}.json"
    assert path.is_file(), f"selected {FAMILY} E2E requires exact thresholds: {path}"
    return json.loads(path.read_text(encoding="utf-8"))["threshold_overrides"]


def _asset(raw: str) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = TEST_ROOT / path
    assert path.is_file(), f"selected {FAMILY} E2E asset does not exist: {path}"
    record_evidence("inputs", {"asset": path})
    return path


def _case_text(case: dict) -> str:
    inputs = case.get("inputs") or {}
    value = str(case.get("prompt") or case.get("test_prompt") or inputs.get("prompt") or "")
    assert value, f"selected {FAMILY} E2E requires a direct prompt"
    return value


def _edit_distance(left: str, right: str) -> float:
    a = " ".join(left.lower().split())
    b = " ".join(right.lower().split())
    previous = list(range(len(b) + 1))
    for index, char_a in enumerate(a, start=1):
        current = [index]
        for offset, char_b in enumerate(b, start=1):
            current.append(
                min(
                    current[-1] + 1, previous[offset] + 1, previous[offset - 1] + (char_a != char_b)
                )
            )
        previous = current
    return previous[-1] / max(len(a), len(b), 1)


_REFERENCE = re.compile(r"<ref>.+?</ref>", re.DOTALL)
_LOCALIZATION = re.compile(r"<box>\s*((?:<[0-9]{1,4}>\s*)+)\s*</box>")
_COORDINATE = re.compile(r"<([0-9]{1,4})>")


def _localizations(text: str) -> tuple[tuple[int, ...], ...]:
    matches = list(_LOCALIZATION.finditer(text))
    assert matches and _REFERENCE.search(text)
    assert text.count("<box>") == text.count("</box>") == len(matches)
    result = []
    for match in matches:
        coordinates = tuple(int(value) for value in _COORDINATE.findall(match.group(1)))
        assert len(coordinates) in {2, 4}
        assert all(0 <= value <= 1000 for value in coordinates)
        if len(coordinates) == 4:
            assert coordinates[2] > coordinates[0] and coordinates[3] > coordinates[1]
        result.append(coordinates)
    assert len({len(coordinates) for coordinates in result}) == 1
    return tuple(result)


def _box_iou(left: tuple[int, ...], right: tuple[int, ...]) -> float:
    assert len(left) == len(right) == 4
    intersection = max(0, min(left[2], right[2]) - max(left[0], right[0])) * max(
        0, min(left[3], right[3]) - max(left[1], right[1])
    )
    left_area = (left[2] - left[0]) * (left[3] - left[1])
    right_area = (right[2] - right[0]) * (right[3] - right[1])
    return intersection / (left_area + right_area - intersection)


def _matched_box_iou(
    left: tuple[tuple[int, ...], ...], right: tuple[tuple[int, ...], ...]
) -> float:
    return max(
        min(_box_iou(first, second) for first, second in zip(left, candidate))
        for candidate in permutations(right)
    )


def _matched_point_distance(
    left: tuple[tuple[int, ...], ...], right: tuple[tuple[int, ...], ...]
) -> float:
    return min(
        max(hypot(first[0] - second[0], first[1] - second[1]) for first, second in zip(left, candidate))
        for candidate in permutations(right)
    )


def _native(
    binary: Path,
    runtime_root: Path,
    bundle: Path,
    model_dir: Path,
    manifest: dict,
    case: dict,
    tmp_path: Path,
):
    manifest["task"]
    image = _asset(case["test_image"])
    return _run_json(
        binary,
        runtime_root,
        bundle,
        manifest,
        case,
        "run",
        "--prompt",
        _case_text(case),
        "--image",
        str(image),
        "--max-new-tokens",
        str(int(case["max_new_tokens"])),
        "--temperature",
        "1",
        "--top-k",
        "1",
    )


def _assert_parity(actual, expected, manifest: dict, case: dict, thresholds: dict) -> None:
    del manifest, case
    actual_text = str(actual["text"]).strip()
    expected_text = str(expected["text"]).strip()
    assert actual_text
    assert _edit_distance(actual_text, expected_text) <= float(
        thresholds["normalized_text_edit_distance"]
    )
    actual_localizations = _localizations(actual_text)
    expected_localizations = _localizations(expected_text)
    assert len(actual_localizations) == len(expected_localizations)
    assert len(actual_localizations[0]) == len(expected_localizations[0])
    if len(actual_localizations[0]) == 2:
        assert _matched_point_distance(
            actual_localizations, expected_localizations
        ) <= float(thresholds["localization_point_distance"])
    else:
        assert _matched_box_iou(actual_localizations, expected_localizations) >= float(
            thresholds["localization_box_iou"]
        )


def _assert_native_vision_health(features) -> None:
    values = np.asarray(features)
    assert values.size > 0
    assert np.isfinite(values).all()
    assert np.any(values != 0)


def test_native_vision_health_rejects_invalid_output() -> None:
    _assert_native_vision_health(np.asarray([1.0], dtype=np.float32))
    for invalid in ([], [0.0], [np.nan]):
        with pytest.raises(AssertionError):
            _assert_native_vision_health(invalid)


def test_grounding_contract_requires_valid_matching_localizations() -> None:
    thresholds = {
        "normalized_text_edit_distance": 0.5,
        "localization_box_iou": 0.9,
        "localization_point_distance": 10.0,
    }
    text = "<ref>vehicle</ref><box><100><100><300><300></box>"
    _assert_parity(
        {"text": text},
        {"text": text},
        {"task": "vision_language_generation"},
        {},
        thresholds,
    )
    with pytest.raises(AssertionError):
        _assert_parity(
            {"text": text + "<box><400><400><500><500></box>"},
            {"text": text},
            {"task": "vision_language_generation"},
            {},
            thresholds,
        )


def test_official_checkpoint_e2e(case_name: str, tmp_path: Path) -> None:
    _, manifest, case = CASES[case_name]
    record_evidence("inputs", {"manifest": manifest, "case": CASES[case_name][-1]})
    model_dir = _model_dir(manifest)
    record_evidence("checkpoint", {"model_dir": str(model_dir), "hf_id": manifest.get("hf_id"), "hf_revision": manifest.get("hf_revision")})
    binary, runtime_root, helper = _runtime(manifest)
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        _build(model_dir, bundle, manifest)
    with evidence_stage("native"):
        from families.locateanything.tests.vision_oracle import native_vision_features

        vision_features = native_vision_features(bundle, _asset(case["test_image"]))
        record_evidence("native_vision_features", vision_features)
    with evidence_stage("compare"):
        _assert_native_vision_health(vision_features)
    with evidence_stage("native"):
        actual = _native(binary, runtime_root, bundle, model_dir, manifest, case, tmp_path)
    record_evidence("native", actual)
    with evidence_stage("reference"):
        expected = official_reference(
            model_dir,
            _asset(case["test_image"]),
            _case_text(case),
            int(case["max_new_tokens"]),
            str(case["reference_precision"]),
            raw_prefix="The capital of France is" if case_name == "locateanything-3b" else None,
        )
    record_evidence("reference", expected)
    with evidence_stage("compare"):
        _assert_parity(actual, expected, manifest, case, record_evidence("thresholds", _thresholds(case_name)))
    with evidence_stage("sdk"):
        from PIL import Image

        with Image.open(_asset(case["test_image"])) as source:
            image = source.convert("RGB")
            rgb = tmp_path / "input.rgb"
            rgb.write_bytes(image.tobytes())
        image_fixture = {"rgb": str(rgb), "height": image.height, "width": image.width,
                         "prompt": _case_text(case), "max_new_tokens": int(case["max_new_tokens"]),
                         "token_ids": actual["token_ids"], "text": actual["text"]}
        fixtures = [image_fixture]
        if raw := expected.get("raw_continuation"):
            raw_actual = _run_json(binary, runtime_root, bundle, manifest, case, "run", "--prompt",
                                   raw["prompt"], "--max-new-tokens", str(raw["max_new_tokens"]))
            assert raw_actual["token_ids"] == raw["token_ids"]
            assert raw_actual["text"] == raw["text"]
            fixtures.append(raw)
        for i, row in enumerate(fixtures):
            fixture = tmp_path / f"sdk-{i}.json"
            fixture.write_text(json.dumps(row), encoding="utf-8")
            command = [str(helper), str(bundle), str(runtime_root), str(fixture)]
            subprocess.run(command, check=True, timeout=900)
            record_evidence("sdk", {"argv": command, "text": row["text"], "token_ids": row["token_ids"]})
