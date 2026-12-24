# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned-checkpoint PoolFormer E2E comparison through CLI and public C/C++ SDKs."""

from __future__ import annotations

import json
import operator
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_enabled, evidence_stage, record_evidence

FAMILY = "poolformer"
TASKS = frozenset({"image_to_class_scores"})
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST_ROOT = TEST_ROOT / "manifests"
CHECKPOINT_FILES = ("config.json", "preprocessor_config.json", "model.safetensors")

# Non-square 480x360 RGB image, 1,000 ImageNet logits. True FP32 native runs
# match Transformers within ~1e-5; 2e-3 guards against preprocessing or graph bugs.
# A case may set its own bound ("max_logit_error"), as the fp16 case does, and a lower
# bound on the cosine similarity of the logits ("min_cosine"), as the FP8 case does.
MAX_LOGIT_ERROR = 2e-3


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
        model_filters.update(item.strip() for item in str(raw).split(",") if item.strip())
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        model_filters.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    testcase_filters = set()
    for raw in config.getoption("--e2e-testcase") or []:
        testcase_filters.update(item.strip() for item in str(raw).split(",") if item.strip())
    if not model_filters and not testcase_filters:
        return (sorted(CASES), False)
    selected = []
    for name, (_, manifest, _) in CASES.items():
        model_match = (
            not model_filters
            or FAMILY in model_filters
            or name in model_filters
            or manifest["name"] in model_filters
        )
        testcase_match = not testcase_filters or name in testcase_filters
        if model_match and testcase_match:
            selected.append(name)
    if not selected:
        owned_models = {FAMILY, *CASES, *(manifest["name"] for _, manifest, _ in CASES.values())}
        only_family_paths = bool(config.args) and all(
            Path(arg.split("::", 1)[0]).resolve().is_relative_to(TEST_ROOT.parent)
            for arg in config.args
        )
        if only_family_paths or (model_filters and model_filters <= owned_models):
            raise pytest.UsageError("The explicit PoolFormer E2E selectors matched no case")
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
    override = f"TRTMC_{FAMILY.upper()}_MODEL_DIR"
    explicit = os.environ.get(override)
    if explicit:
        model_dir = _required_path(explicit, override)
    else:
        from huggingface_hub import snapshot_download

        try:
            model_dir = Path(
                snapshot_download(
                    repo_id=manifest["hf_id"],
                    revision=manifest["hf_revision"],
                    allow_patterns=list(CHECKPOINT_FILES),
                    local_files_only=True,
                )
            )
        except Exception as error:
            raise AssertionError(
                f"selected {FAMILY} E2E requires the exact cached checkpoint {manifest['hf_id']}"
            ) from error
    missing = [name for name in CHECKPOINT_FILES if not (model_dir / name).is_file()]
    assert not missing, f"selected {FAMILY} E2E snapshot is missing {', '.join(missing)}"
    return model_dir


def _environment() -> tuple[Path, Path, Path]:
    binary = _required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    runtime_root = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    build_dir = _required_path(os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR")
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file()
    assert (runtime_root / f"libtrtmc_model_{FAMILY}.so").is_file()
    import torch

    assert torch.cuda.is_available(), f"selected {FAMILY} E2E requires CUDA"
    return binary, runtime_root, build_dir


def _build_test_image(path: Path) -> tuple[int, int, bytes]:
    """Generate a deterministic non-square 480x360 RGB image to exercise aspect-preserving resize."""
    from PIL import Image, ImageDraw

    width, height = 480, 360
    yy, xx = np.mgrid[0:height, 0:width]
    r = ((xx * 255) // (width - 1)).astype(np.uint8)
    g = ((yy * 255) // (height - 1)).astype(np.uint8)
    b = (((xx * 3 + yy * 5) // 8) % 256).astype(np.uint8)
    image = Image.fromarray(np.stack([r, g, b], axis=-1), mode="RGB")
    draw = ImageDraw.Draw(image)
    draw.rectangle((90, 60, 390, 300), fill=(225, 195, 155), outline=(40, 30, 20), width=6)
    draw.ellipse((148, 88, 332, 272), fill=(247, 239, 221), outline=(38, 33, 28), width=9)
    for label, location in (
        ("12", (240, 109)),
        ("3", (309, 180)),
        ("6", (240, 251)),
        ("9", (171, 180)),
    ):
        draw.text(location, label, fill=(38, 33, 28), anchor="mm")
    draw.line(((194, 150), (240, 180), (280, 132)), fill=(38, 33, 28), width=6)
    draw.ellipse((235, 175, 245, 185), fill=(165, 57, 31))
    image.save(path)
    return width, height, image.tobytes()


def _run_json(command: list[str], runtime_root: Path, timeout: int) -> dict:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(
        value for value in (str(runtime_root), env.get("LD_LIBRARY_PATH", "")) if value
    )
    completed = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout,
    )
    diagnostic = f"stdout: {completed.stdout[-1000:]}\nstderr: {completed.stderr[-1000:]}"
    assert completed.returncode == 0, f"consumer failed ({completed.returncode}): {diagnostic}"
    payloads = []
    for line in completed.stdout.splitlines():
        start = line.find("{")
        if start >= 0:
            try:
                payloads.append(json.loads(line[start:]))
            except json.JSONDecodeError:
                pass
    assert payloads, f"consumer returned no JSON: {diagnostic}"
    return payloads[-1]


def _reference(model_dir: Path, image_path: Path) -> tuple[np.ndarray, list[str]]:
    import torch
    from PIL import Image
    from transformers import PoolFormerForImageClassification, PoolFormerImageProcessor

    saved_tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        processor = PoolFormerImageProcessor.from_pretrained(model_dir, local_files_only=True)
        model = PoolFormerForImageClassification.from_pretrained(
            model_dir, local_files_only=True, dtype=torch.float32
        ).eval()
        with Image.open(image_path) as source:
            inputs = processor(images=source.convert("RGB"), return_tensors="pt")
        with torch.inference_mode():
            outputs = model(**inputs)
        logits = outputs.logits[0].numpy().astype(np.float32)
        labels = [model.config.id2label[index] for index in range(logits.size)]
        return logits, labels
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved_tf32


def _record_input_preview(image_path: Path) -> None:
    record_evidence("inputs", {"prompt": "Classify the RGB image.", "image": image_path})


def _prediction_preview(
    logits: np.ndarray, labels: list[str], *, score_kind: str = "logit"
) -> dict:
    top_class = int(logits.argmax())
    return {
        "top_class": top_class,
        "text": f"{labels[top_class]} (class {top_class})",
        "labels": labels,
        "score_kind": score_kind,
        "logits": logits,
    }


def _record_prediction_previews(
    native_logits: np.ndarray,
    native_labels: list[str],
    reference_logits: np.ndarray,
    reference_labels: list[str],
    *,
    score_kind: str = "logit",
) -> tuple[dict, dict]:
    native = _prediction_preview(native_logits, native_labels, score_kind=score_kind)
    reference = _prediction_preview(reference_logits, reference_labels)
    record_evidence("native", native)
    record_evidence("reference", reference)
    return native, reference


def _record_reference_checks(
    tmp_path: Path, native: dict, reference: dict, max_abs_error: float, limit: float
) -> None:
    if not evidence_enabled():
        return
    native_path = tmp_path / "native-logits.npy"
    reference_path = tmp_path / "reference-logits.npy"
    np.save(native_path, native["logits"], allow_pickle=False)
    np.save(reference_path, reference["logits"], allow_pickle=False)
    compared = [
        (
            "score_shape",
            "Logit shapes match",
            int(native["logits"].shape == reference["logits"].shape),
            "==",
            1,
        ),
        (
            "label_order",
            "Class labels match",
            int(native["labels"] == reference["labels"]),
            "==",
            1,
        ),
        ("top_class", "Predicted class ID", native["top_class"], "==", reference["top_class"]),
        ("logit_error", "Maximum absolute logit error", max_abs_error, "<=", limit),
    ]
    contracts = [
        (
            "finite_native_logits",
            "Native logit values are finite",
            int(np.isfinite(native["logits"]).all()),
            "==",
            1,
        ),
        (
            "finite_reference_logits",
            "Reference logit values are finite",
            int(np.isfinite(reference["logits"]).all()),
            "==",
            1,
        ),
        ("score_kind", "Native scores are logits", int(native["score_kind"] == "logit"), "==", 1),
    ]
    ops = {"==": operator.eq, "<=": operator.le}
    record_evidence(
        "reference_comparison",
        {
            "label": "PoolFormer checkpoint logits",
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
                    "operator": rel,
                    "expected": expected,
                    "passed": ops[rel](actual, expected),
                }
                for scope, rows in (("independent_reference", compared), ("contract", contracts))
                for name, label, actual, rel, expected in rows
            ],
        },
    )


def test_official_checkpoint_e2e(case_name: str, tmp_path: Path) -> None:
    _, manifest, case = CASES[case_name]
    model_dir = _model_dir(manifest)
    binary, runtime_root, build_dir = _environment()
    bundle = tmp_path / manifest["bundle"]

    image_path = tmp_path / "wall_clock_480x360.png"
    width, height, rgb_bytes = _build_test_image(image_path)
    rgb_file = tmp_path / "synthetic_480x360.rgb"
    rgb_file.write_bytes(rgb_bytes)
    _record_input_preview(image_path)

    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir=model_dir,
                output_path=bundle,
                family=FAMILY,
                task=manifest["task"],
                precision=manifest["precision"],
                quantization=manifest.get("quantization"),
                tensor_parallel_size=manifest["tensor_parallel_size"],
            )
        )

    timeout = int(case.get("runtime_timeout_s", 1800))
    with evidence_stage("native"):
        cli_payload = _run_json(
            [
                str(binary),
                "classify",
                str(bundle),
                "--runtime-root",
                str(runtime_root),
                "--task",
                manifest["task"],
                "--image",
                str(image_path),
            ],
            runtime_root,
            timeout,
        )
        c_payload = _run_json(
            [
                str(build_dir / f"test_{FAMILY}_sdk_c"),
                str(bundle),
                str(runtime_root),
                str(width),
                str(height),
                str(rgb_file),
            ],
            runtime_root,
            timeout,
        )
        cpp_payload = _run_json(
            [
                str(build_dir / f"test_{FAMILY}_sdk_cpp"),
                str(bundle),
                str(runtime_root),
                str(width),
                str(height),
                str(rgb_file),
            ],
            runtime_root,
            timeout,
        )

    with evidence_stage("reference"):
        reference_logits, reference_labels = _reference(model_dir, image_path)

    cli_logits = np.asarray(cli_payload["scores"], dtype=np.float32)
    c_logits = np.asarray(c_payload["scores"], dtype=np.float32)
    cpp_logits = np.asarray(cpp_payload["scores"], dtype=np.float32)
    native_labels = cli_payload["labels"]

    with evidence_stage("compare"):
        assert cli_logits.shape == reference_logits.shape
        assert c_logits.shape == reference_logits.shape
        assert cpp_logits.shape == reference_logits.shape
        assert np.isfinite(cli_logits).all()
        assert np.isfinite(reference_logits).all()
        assert native_labels == reference_labels
        assert cli_payload["score_kind"] == "logit"
        assert c_payload["score_kind"] == "logit"
        assert cpp_payload["score_kind"] == "logit"
        assert np.allclose(c_logits, cpp_logits, atol=1e-6, rtol=0)
        assert float(np.max(np.abs(cli_logits - cpp_logits))) <= 1e-5

        max_abs_error = float(np.max(np.abs(cli_logits - reference_logits)))
        native, reference = _record_prediction_previews(
            cli_logits,
            native_labels,
            reference_logits,
            reference_labels,
            score_kind=cli_payload["score_kind"],
        )
        limit = case.get("max_logit_error", MAX_LOGIT_ERROR)
        _record_reference_checks(tmp_path, native, reference, max_abs_error, limit)
        cosine = float(
            np.dot(cli_logits, reference_logits)
            / (np.linalg.norm(cli_logits) * np.linalg.norm(reference_logits))
        )
        print(
            f"PoolFormer {case_name}: max absolute logit error {max_abs_error:.6g}, "
            f"cosine {cosine:.6f}"
        )
        assert max_abs_error <= limit, f"max_abs_error={max_abs_error}"
        if "min_cosine" in case:
            assert cosine >= case["min_cosine"], f"cosine={cosine}"
        native_top, ref_top = native["top_class"], reference["top_class"]
        assert native_top == ref_top
        assert int(c_payload["top_class"]) == ref_top
        assert int(cpp_payload["top_class"]) == ref_top
        assert c_payload["top_label"] == cpp_payload["top_label"] == reference_labels[ref_top]
