# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct build, native-runtime, and official-reference E2E for chronos_bolt."""

from __future__ import annotations

from tools.e2e_evidence import evidence_stage, record_evidence
import json
import os
import shutil
import subprocess
from functools import cache
from pathlib import Path
import pytest
import numpy as np
from tensorrt_model_connect import BuildRequest, build

FAMILY = "chronos_bolt"
TASKS = frozenset({"series_to_quantile_forecast"})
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


def _runtime(manifest: dict) -> tuple[Path, Path]:
    binary = _required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    runtime_root = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file()
    assert (runtime_root / f"libtrtmc_model_{FAMILY}.so").is_file()
    import torch

    required_gpus = int(manifest["tensor_parallel_size"])
    assert torch.cuda.is_available(), f"selected {FAMILY} E2E requires CUDA"
    assert torch.cuda.device_count() >= required_gpus, (
        f"selected {FAMILY} E2E requires {required_gpus} GPUs, found {torch.cuda.device_count()}"
    )
    return (binary, runtime_root)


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
            "-np",
            str(manifest["tensor_parallel_size"]),
            *invocation,
        ]
    env = os.environ.copy()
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
    record_evidence("commands", {"argv": getattr(completed, "args", None)})
    record_evidence("native", {"stdout": getattr(completed, "stdout", None), "stderr": getattr(completed, "stderr", None)})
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


def _relative_l2(left, right) -> float:
    a = np.asarray(left, dtype=np.float64).reshape(-1)
    b = np.asarray(right, dtype=np.float64).reshape(-1)
    assert a.shape == b.shape and a.size > 0
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))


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
    inputs = case["inputs"]
    values = np.asarray(inputs["past_values"], dtype=np.float32)
    mask = np.ones_like(values)
    input_path = tmp_path / "values.f32"
    mask_path = tmp_path / "mask.f32"
    values.tofile(input_path)
    record_evidence("inputs", {"raw_file": input_path})
    mask.tofile(mask_path)
    record_evidence("inputs", {"raw_file": mask_path})
    payload = _run_json(
        binary,
        runtime_root,
        bundle,
        manifest,
        case,
        "forecast",
        "--input",
        str(input_path),
        "--mask",
        str(mask_path),
        "--frequency",
        str(inputs.get("frequency", 0)),
    )
    payload["input_values"] = values.tolist()
    payload["input_mask"] = mask.tolist()
    return payload


@cache
def _reference_pipeline(model_dir: Path):
    import torch
    from chronos import ChronosBoltPipeline

    return ChronosBoltPipeline.from_pretrained(model_dir, device_map="cpu", dtype=torch.float32)


def _official_reference(model_dir: Path, manifest: dict, case: dict, tmp_path: Path):
    manifest["task"]
    import torch

    inputs = case["inputs"]
    pipeline = _reference_pipeline(model_dir)
    context = torch.tensor(inputs["past_values"], dtype=torch.float32)
    with torch.no_grad():
        value = pipeline.predict(
            context,
            prediction_length=pipeline.model_prediction_length,
            limit_prediction_length=True,
        )
    levels = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))["chronos_config"][
        "quantiles"
    ]
    return {"values": value.float().cpu().numpy(), "quantile_levels": [float(v) for v in levels]}


def _assert_parity(actual, expected, manifest: dict, case: dict, thresholds: dict) -> None:
    left = np.asarray(actual["values"])
    shape = tuple(int(value) for value in actual["shape"])
    assert shape and all(value > 0 for value in shape)
    assert left.size == int(np.prod(shape))
    left = left.reshape(shape)
    right = np.asarray(expected["values"])
    # The Task returns [quantile, horizon, channel]; the official model returns
    # [batch, quantile, horizon] for its single univariate batch item.
    assert left.ndim == 3 and left.shape[2] == 1 and right.ndim == 3 and right.shape[0] == 1
    right = right[0][:, :, None]
    assert left.shape == right.shape and left.size > 0
    assert right.shape[0] > 1
    assert actual["task"] == manifest["task"]
    assert actual["axes"] == ["quantile", "horizon", "channel"]
    assert actual["horizon_steps"] == list(range(1, right.shape[1] + 1))
    assert actual["quantile_levels"] == pytest.approx(expected["quantile_levels"], abs=1e-12)
    assert np.isfinite(left).all() and np.isfinite(right).all()
    print(
        f"chronos_bolt relative L2 {_relative_l2(left, right):.3e} (limit {thresholds['relative_l2']}),"
        f" max pointwise error {np.max(np.abs(left.reshape(-1) - right.reshape(-1))):.3e}"
        f" (limit {thresholds['max_pointwise_error']})"
    )
    assert _relative_l2(left, right) <= float(thresholds["relative_l2"])
    assert np.max(np.abs(left.reshape(-1) - right.reshape(-1))) <= float(
        thresholds["max_pointwise_error"]
    )


def _assert_sdk_consumers(
    runtime_root: Path,
    bundle: Path,
    manifest: dict,
    case: dict,
    tmp_path: Path,
    expected: dict,
    thresholds: dict,
) -> None:
    if int(manifest["tensor_parallel_size"]) != 1:
        return
    build_root = _required_path(os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR")
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(
        value for value in (str(runtime_root), env.get("LD_LIBRARY_PATH", "")) if value
    )
    for language in ("c", "cpp"):
        consumer = build_root / f"test_chronos_bolt_sdk_{language}"
        assert consumer.is_file(), f"build the Chronos-Bolt {language} SDK consumer first"
        invocation = [str(consumer), str(bundle), str(runtime_root), str(tmp_path / "values.f32")]
        completed = subprocess.run(
            invocation,
            check=True,
            capture_output=True,
            text=True,
            env=env,
            timeout=int(case.get("runtime_timeout_s", 3600)),
        )
        record_evidence("commands", {"argv": invocation})
        payload = json.loads(completed.stdout)
        record_evidence("native", {"sdk_language": language, **payload})
        _assert_parity(payload, expected, manifest, case, thresholds)


_QUANTILES = [0.1, 0.5, 0.9]


def test_forecast_contract_requires_multiple_quantiles() -> None:
    expected = {"values": np.asarray([[[0.1, 0.2]]], dtype=np.float32), "quantile_levels": [0.5]}
    with pytest.raises(AssertionError):
        _assert_parity(
            {
                "values": np.asarray([0.1, 0.2], dtype=np.float32),
                "shape": [1, 2, 1],
                "task": "series_to_quantile_forecast",
                "axes": ["quantile", "horizon", "channel"],
                "horizon_steps": [1, 2],
                "quantile_levels": [0.5],
            },
            expected,
            {"task": "series_to_quantile_forecast"},
            {},
            {"relative_l2": 1.0, "max_pointwise_error": 1.0},
        )


def test_forecast_contract_preserves_values_levels_and_axes() -> None:
    values = np.arange(6, dtype=np.float32).reshape(3, 2) / 4.0
    expected = {"values": values[None, :, :], "quantile_levels": _QUANTILES}
    actual = {
        "task": "series_to_quantile_forecast",
        "values": values.reshape(-1).tolist(),
        "shape": [3, 2, 1],
        "axes": ["quantile", "horizon", "channel"],
        "horizon_steps": [1, 2],
        "quantile_levels": _QUANTILES,
    }
    gates = {"relative_l2": 1.0e-6, "max_pointwise_error": 1.0e-6}
    manifest = {"task": "series_to_quantile_forecast"}
    _assert_parity(actual, expected, manifest, {}, gates)
    for changed in (
        {"values": [0.0, 0.25, 0.5, 0.75, 1.0, 1.75]},
        {"shape": [2, 3, 1]},
        {"axes": ["horizon", "quantile", "channel"]},
        {"horizon_steps": [0, 1]},
        {"quantile_levels": [0.1, 0.5, 0.95]},
        {"task": "series_to_point_forecast"},
    ):
        with pytest.raises(AssertionError):
            _assert_parity({**actual, **changed}, expected, manifest, {}, gates)
    with pytest.raises(AssertionError):
        _assert_parity(
            actual,
            {"values": np.stack([values, values]), "quantile_levels": _QUANTILES},
            manifest,
            {},
            gates,
        )


def test_official_checkpoint_e2e(case_name: str, tmp_path: Path) -> None:
    _, manifest, case = CASES[case_name]
    record_evidence("inputs", {"manifest": manifest, "case": CASES[case_name][-1]})
    model_dir = _model_dir(manifest)
    record_evidence("checkpoint", {"model_dir": str(model_dir), "hf_id": manifest.get("hf_id"), "hf_revision": manifest.get("hf_revision")})
    binary, runtime_root = _runtime(manifest)
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        _build(model_dir, bundle, manifest)
    from families.chronos_bolt.tests.etth1 import CASE as ETTH1_CASE

    if case_name == ETTH1_CASE:
        from families.chronos_bolt.tests.etth1 import GATES, windows

        for index, inputs in enumerate(windows()):
            window_root = tmp_path / f"etth1-{index:02}"
            window_root.mkdir()
            window_case = {**case, "inputs": inputs}
            record_evidence("inputs", {"window_index": index, "case": window_case})
            with evidence_stage("native"):
                actual = _native(
                    binary, runtime_root, bundle, model_dir, manifest, window_case, window_root
                )
            record_evidence("native", actual)
            with evidence_stage("reference"):
                expected = _official_reference(model_dir, manifest, window_case, window_root)
            record_evidence("reference", expected)
            with evidence_stage("compare"):
                record_evidence("thresholds", GATES)
                _assert_parity(actual, expected, manifest, window_case, GATES)
                _assert_sdk_consumers(
                    runtime_root, bundle, manifest, window_case, window_root, expected, GATES
                )
        return
    with evidence_stage("native"):
        actual = _native(binary, runtime_root, bundle, model_dir, manifest, case, tmp_path)
    record_evidence("native", actual)
    with evidence_stage("reference"):
        expected = _official_reference(model_dir, manifest, case, tmp_path)
    record_evidence("reference", expected)
    with evidence_stage("compare"):
        thresholds = record_evidence("thresholds", _thresholds(case_name))
        _assert_parity(actual, expected, manifest, case, thresholds)
        _assert_sdk_consumers(runtime_root, bundle, manifest, case, tmp_path, expected, thresholds)
