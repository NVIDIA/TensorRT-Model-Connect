# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct build, native-runtime, and official-reference E2E for timm_mobilenetv4."""

from __future__ import annotations

from tools.e2e_evidence import evidence_stage, record_evidence
import json
import math
import os
import subprocess
from pathlib import Path
import pytest
from tensorrt_model_connect import BuildRequest, build

FAMILY = "timm_mobilenetv4"
TASKS = frozenset({"image_to_class_scores"})
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST_ROOT = TEST_ROOT / "manifests"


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


def _runtime() -> tuple[Path, Path]:
    binary = _required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    runtime_root = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file()
    assert (runtime_root / f"libtrtmc_model_{FAMILY}.so").is_file()
    import torch

    assert torch.cuda.is_available(), f"selected {FAMILY} E2E requires CUDA"
    assert torch.cuda.device_count() >= 1, f"selected {FAMILY} E2E requires one GPU"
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


def _asset(raw: str) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = TEST_ROOT / path
    assert path.is_file(), f"selected {FAMILY} E2E asset does not exist: {path}"
    record_evidence("inputs", {"asset": path})
    return path


def _native(
    binary: Path,
    runtime_root: Path,
    bundle: Path,
    case: dict,
):
    return _run_json(
        binary,
        runtime_root,
        bundle,
        case,
        "classify",
        "--image",
        str(_asset(case["test_image"])),
    )


def _official_reference(model_dir: Path, case: dict):
    """The timm fp32 logits of the case image (TF32 off), as a list."""
    import torch
    import timm
    from PIL import Image
    from safetensors.torch import load_file
    from timm.data import create_transform, resolve_model_data_config

    image = Image.open(_asset(case["test_image"])).convert("RGB")
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    model = timm.create_model(
        config["architecture"],
        pretrained=False,
        num_classes=int(config["num_classes"]),
    )
    model.load_state_dict(load_file(str(model_dir / "model.safetensors")), strict=True)
    model.pretrained_cfg = config["pretrained_cfg"]
    model = model.to("cuda").eval()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    transform = create_transform(**resolve_model_data_config(model), is_training=False)
    pixels = transform(image).unsqueeze(0).to("cuda")
    with torch.no_grad():
        logits = model(pixels)
    return [float(value) for value in logits.float().cpu().reshape(-1)]


def _logit_cosine(actual: list[float], expected: list[float]) -> float:
    assert len(actual) == len(expected)
    dot = sum(a * b for a, b in zip(actual, expected))
    return dot / (math.sqrt(sum(a * a for a in actual)) * math.sqrt(sum(b * b for b in expected)))


def _assert_parity(actual, expected: int, logits: list[float], cosine_floor) -> None:
    """Top-1 parity; an FP8 case also bounds the cosine of the logits to the timm logits.

    The cosine fails a build whose activation scales are wrong while its top-1 can still
    match.
    """
    assert int(actual["top_class"]) == expected
    if cosine_floor is not None:
        cosine = _logit_cosine(actual["logits"], logits)
        record_evidence("compare", {"logit_cosine": cosine})
        assert cosine >= float(cosine_floor), f"logit cosine {cosine:.6f} < {cosine_floor}"


def _assert_sdk_consumers(
    runtime_root: Path, bundle: Path, case: dict, model_config: dict, expected: int, tmp_path: Path
) -> None:
    import numpy as np
    from PIL import Image

    native_build = _required_path(os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR")
    image = np.asarray(Image.open(_asset(case["test_image"])).convert("RGB"), dtype=np.float32)
    image /= np.float32(255.0)
    raw_image = tmp_path / "sdk-input.rgb.f32"
    image.tofile(raw_image)
    outputs = []
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(
        value for value in (str(runtime_root), env.get("LD_LIBRARY_PATH", "")) if value
    )
    for language in ("c", "cpp"):
        consumer = native_build / f"test_timm_mobilenetv4_sdk_{language}"
        assert consumer.is_file(), f"build the family-owned SDK consumer: {consumer.name}"
        completed = subprocess.run(
            [
                str(consumer),
                str(bundle),
                str(runtime_root),
                str(raw_image),
                str(image.shape[0]),
                str(image.shape[1]),
            ],
            check=True,
            capture_output=True,
            text=True,
            env=env,
            timeout=int(case.get("runtime_timeout_s", 3600)),
        )
        payloads = [json.loads(line) for line in completed.stdout.splitlines() if line.startswith("{")]
        assert len(payloads) == 1, f"SDK {language} consumer must return one result"
        actual = payloads[0]
        record_evidence(f"sdk_{language}", actual)
        assert actual["task"] == "image_to_class_scores"
        assert actual["kind"] == "logit" and actual["score_kind"] == 1
        assert actual["score_count"] == len(actual["scores"]) == int(model_config["num_classes"])
        assert all(math.isfinite(value) for value in actual["scores"])
        assert actual["top_class"] == expected
        assert actual["top_score"] == max(actual["scores"])
        assert actual["vocabulary_id"] == model_config.get("vocabulary_id", "")
        assert actual["labels"] == model_config.get("label_names", [])
        outputs.append(actual)
    # Both SDKs receive identical pixels. The original CLI test above keeps
    # its JPEG decoder and the unchanged top-1 timm oracle.
    assert outputs[0] == outputs[1]


def _assert_semantic_results(
    actual: dict, expected, model_dir: Path, runtime_root: Path,
    bundle: Path, case: dict, tmp_path: Path,
) -> None:
    model_config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    assert actual["score_kind"] == "logit"
    assert actual["scores"] == actual["logits"]
    assert len(actual["logits"]) == int(model_config["num_classes"])
    assert all(math.isfinite(value) for value in actual["logits"])
    assert actual["top_score"] == max(actual["logits"])
    assert actual["vocabulary_id"] == model_config.get("vocabulary_id", "")
    assert actual["labels"] == model_config.get("label_names", [])
    _assert_sdk_consumers(
        runtime_root, bundle, case, model_config, expected, tmp_path
    )


def test_official_checkpoint_e2e(case_name: str, tmp_path: Path) -> None:
    _, manifest, case = CASES[case_name]
    record_evidence("inputs", {"manifest": manifest, "case": CASES[case_name][-1]})
    cosine_floor = case.get("logit_cosine_floor")
    record_evidence("thresholds", {"top1_match": True, "logit_cosine_floor": cosine_floor})
    model_dir = _model_dir(manifest)
    record_evidence(
        "checkpoint",
        {
            "model_dir": str(model_dir),
            "hf_id": manifest.get("hf_id"),
            "hf_revision": manifest.get("hf_revision"),
        },
    )
    binary, runtime_root = _runtime()
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        _build(model_dir, bundle, manifest)
    with evidence_stage("native"):
        actual = _native(binary, runtime_root, bundle, case)
    record_evidence("native", actual)
    with evidence_stage("reference"):
        logits = _official_reference(model_dir, case)
        expected = max(range(len(logits)), key=logits.__getitem__)
    record_evidence("reference", {"top_class": expected, "logits": logits})
    with evidence_stage("compare"):
        _assert_parity(actual, expected, logits, cosine_floor)
    with evidence_stage("sdk"):
        _assert_semantic_results(actual, expected, model_dir, runtime_root, bundle, case, tmp_path)


def test_official_checkpoint_e2e_invokes_public_sdk_checks(tmp_path: Path, monkeypatch):
    actual = {"top_class": 0, "logits": [2.0, 1.0]}
    expected = 0
    calls = []
    monkeypatch.setitem(globals(), "_model_dir", lambda manifest: tmp_path)
    monkeypatch.setitem(globals(), "_runtime", lambda: (tmp_path / "trtmc", tmp_path))
    monkeypatch.setitem(globals(), "_build", lambda *args: None)
    monkeypatch.setitem(globals(), "_native", lambda *args: actual)
    monkeypatch.setitem(globals(), "_official_reference", lambda *args: [2.0, 1.0])
    monkeypatch.setitem(globals(), "_assert_semantic_results", lambda *args: calls.append(args))
    name = next(iter(CASES))
    _, manifest, case = CASES[name]
    test_official_checkpoint_e2e(name, tmp_path)
    assert calls == [(actual, expected, tmp_path, tmp_path, tmp_path / manifest["bundle"],
                      case, tmp_path)]
