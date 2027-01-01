# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare native metric geometry to the pinned Transformers checkpoint."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from tensorrt_model_connect.build import BuildRequest, build
from tools.e2e_evidence import evidence_stage, mark_loaded, record_evidence
from tools.variant_coverage import covers_variant

TEST_ROOT = Path(__file__).resolve().parent
MANIFESTS = {
    manifest["name"]: manifest
    for manifest in (
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((TEST_ROOT / "manifests").glob("*.json"))
    )
}
# The FP32 manifest pins the checkpoint; every manifest uses the same one.
MANIFEST = MANIFESTS["depth-pro-hf"]
FAMILY = MANIFEST["family"]
CASES = {
    case["name"]: (manifest, case)
    for manifest in MANIFESTS.values()
    for case in manifest["testcases"]
}
# Bounds of the FP32 build; reduced-precision cases set their own in the manifest.
DEFAULT_LIMITS = {
    "depth_relative_l2": 0.002,
    "points_relative_l2": 0.002,
    "normalized_focal_relative_error": 0.0005,
}


def _names(config, option):
    return {
        value.strip()
        for entry in (config.getoption(option) or [])
        for value in entry.split(",")
        if value.strip()
    }


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    models = _names(config, "--e2e-model")
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        for line in Path(models_file).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                models.add(line)
    requested = _names(config, "--e2e-testcase")
    if not (models or requested):
        metafunc.parametrize("case_name", [])
        return
    supported = {FAMILY, *MANIFESTS, *CASES}
    selected = [
        name
        for name, (manifest, _) in CASES.items()
        if (not models or models & {FAMILY, manifest["name"], name})
        and (not requested or name in requested)
    ]
    family_root = TEST_ROOT.parent
    local = all(
        Path(arg.split("::", 1)[0]).resolve().is_relative_to(family_root) for arg in config.args
    )
    if local and (requested - set(selected) or models - supported or not selected):
        raise pytest.UsageError("The requested selection does not match a DepthPro E2E case")
    if requested and models & supported and not selected:
        raise pytest.UsageError("The requested testcase does not match the DepthPro model selector")
    metafunc.parametrize("case_name", selected)


def check_testcase_selection(request):
    requested = _names(request.config, "--e2e-testcase")
    if not requested:
        return
    collected = set()
    for item in request.session.items:
        test_name = getattr(item, "originalname", "") or ""
        params = getattr(getattr(item, "callspec", None), "params", {})
        case = params.get("case_name")
        if test_name.startswith("test_") and test_name.endswith("e2e") and isinstance(case, str):
            collected.add(case)
    missing = requested - collected
    if missing:
        pytest.fail(f"--e2e-testcase names no collected E2E case: {', '.join(sorted(missing))}")


def _input(case, tmp_path):
    from PIL import Image

    asset = TEST_ROOT / case["image"]
    path = tmp_path / "input.png"
    with Image.open(asset) as image:
        image.convert("RGB").save(path)
    return path


def _native(path, bundle, result_dir):
    import numpy as np

    binary = Path(os.environ["TRTMC_BINARY"]).resolve(strict=True)
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"]).resolve(strict=True)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        part for part in (str(runtime), env.get("LD_LIBRARY_PATH")) if part
    )
    args = [
        str(binary),
        "geometry",
        str(bundle),
        "--runtime-root",
        str(runtime),
        "--image",
        str(path),
        "--output",
        str(result_dir),
    ]
    record_evidence("commands", {"argv": args})
    result = subprocess.run(
        args, env=env, capture_output=True, text=True, timeout=1200, check=False
    )
    assert result.returncode == 0, f"native geometry failed: {result.stderr}"
    payload = json.loads((result_dir / "intrinsics.json").read_text(encoding="utf-8"))
    h, w = payload["height"], payload["width"]
    assert payload["normalized"] is True and h > 0 and w > 0
    return (
        np.fromfile(result_dir / "depth.f32", dtype=np.float32).reshape(h, w),
        np.fromfile(result_dir / "points.f32", dtype=np.float32).reshape(h, w, 3),
        np.asarray(payload["intrinsics"], dtype=np.float64),
        np.fromfile(result_dir / "mask.u8", dtype=np.uint8).reshape(h, w),
    )


def _reference(snapshot, path, monkeypatch):
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, DepthProForDepthEstimation

    assert torch.cuda.is_available(), "selected DepthPro E2E requires CUDA"
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    # The large FP32 decoder can cause cuDNN to select a >100 GiB workspace.
    # ATen's CUDA convolutions preserve the reference graph at a smaller peak.
    monkeypatch.setattr(torch.backends.cudnn, "enabled", False)
    model = (
        DepthProForDepthEstimation.from_pretrained(
            snapshot, dtype=torch.float32, attn_implementation="sdpa", local_files_only=True
        )
        .eval()
        .cuda()
    )
    assert MANIFEST["trust_remote_code"] is False
    processor = AutoImageProcessor.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False
    )
    with Image.open(path) as image, torch.inference_mode():
        h, w = image.height, image.width
        out = model(**processor(images=image, return_tensors="pt").to("cuda"))
        prediction = processor.post_process_depth_estimation(out, target_sizes=[(h, w)])[0]
        depth = prediction["predicted_depth"].float().cpu().numpy()
        focal = float(prediction["focal_length"])
    intrinsics = np.array([[focal / w, 0, 0.5], [0, focal / h, 0.5], [0, 0, 1]])
    y, x = np.indices((h, w), dtype=np.float64)
    xyz = np.stack(((x - w / 2) * depth / focal, (y - h / 2) * depth / focal, depth), axis=-1)
    return depth, xyz, intrinsics


def _render(depth, low, high, path):
    import numpy as np
    from PIL import Image

    # A shared logarithmic scale makes both nearby and distant surfaces visible.
    shade = np.clip((np.log(depth) - low) / (high - low), 0, 1)
    Image.fromarray(np.rint(255 * (1 - shade)).astype(np.uint8)).save(path)
    return path


def _relative_l2(actual, reference):
    import numpy as np

    actual = np.asarray(actual, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    return float(
        np.linalg.norm((actual - reference).reshape(-1)) / np.linalg.norm(reference.reshape(-1))
    )


def _compare(native, reference, tmp_path, limits=None):
    import numpy as np

    limits = {**DEFAULT_LIMITS, **(limits or {})}
    native_depth, native_points, native_k, mask = native
    reference_depth, reference_points, reference_k = reference
    assert native_depth.shape == reference_depth.shape
    assert native_points.shape == reference_points.shape
    assert native_k.shape == reference_k.shape == (3, 3)
    assert np.isfinite(native_depth).all() and np.all(native_depth > 0)
    assert np.isfinite(native_points).all() and np.isfinite(native_k).all()
    assert np.all(mask == 1)
    np.testing.assert_array_equal(native_points[..., 2], native_depth)

    focal_error = max(
        abs(native_k[0, 0] / reference_k[0, 0] - 1), abs(native_k[1, 1] / reference_k[1, 1] - 1)
    )
    structural_terms = ([0, 0, 1, 1, 2, 2, 2], [1, 2, 0, 2, 0, 1, 2])
    # Focal lengths use their numeric bound above; the seven structural entries are exact.
    np.testing.assert_allclose(
        native_k[structural_terms], reference_k[structural_terms], rtol=0, atol=0
    )
    # One vehicle scene on B300: healthy FP32 L2 errors were <6e-6 and focal error <3e-7.
    # Omitting calibration, assuming square normalized intrinsics or adding 0.25
    # degrees to FOV gives 0.307, 0.154 and 0.00475 respectively on that scene.
    values = {
        "depth_relative_l2": _relative_l2(native_depth, reference_depth),
        "points_relative_l2": _relative_l2(native_points, reference_points),
        "normalized_focal_relative_error": float(focal_error),
    }
    results = tuple((name, value, limits[name]) for name, value in values.items())
    checks = [
        {
            "name": name,
            "scope": "independent_reference",
            "actual": value,
            "operator": "<=",
            "expected": limit,
            "passed": value <= limit,
        }
        for name, value, limit in results
    ]
    low, high = np.percentile(np.log(reference_depth), (1, 99))
    assert high > low, "Reference depth is missing a usable range for the scene"
    native_png = _render(native_depth, low, high, tmp_path / "native_depth.png")
    ref_png = _render(reference_depth, low, high, tmp_path / "reference_depth.png")
    record_evidence("native", {"image": native_png, "intrinsics": native_k.tolist()})
    record_evidence("reference", {"image": ref_png, "intrinsics": reference_k.tolist()})
    record_evidence(
        "reference_comparison",
        {
            "label": "Metric depth, camera points and focal length",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_png,
            "reference": ref_png,
            "checks": checks,
        },
    )
    assert all(check["passed"] for check in checks), checks


def offline_snapshot():
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=MANIFEST["hf_id"],
            revision=MANIFEST["hf_revision"],
            local_files_only=True,
            allow_patterns=["config.json", "preprocessor_config.json", "model.safetensors"],
        )
    )


@covers_variant(precision="fp16")
@covers_variant(precision="fp32")
@pytest.mark.gpu
def test_e2e(case_name, tmp_path, monkeypatch, request):
    check_testcase_selection(request)
    manifest, case = CASES[case_name]
    assert manifest["hf_id"] == MANIFEST["hf_id"]
    assert manifest["hf_revision"] == MANIFEST["hf_revision"]
    snapshot = offline_snapshot()
    path = _input(case, tmp_path)
    record_evidence("inputs", {"image": path, "manifest": manifest["name"]})
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir=snapshot,
                output_path=bundle,
                family=FAMILY,
                task=manifest["task"],
                precision=manifest["precision"],
                quantization=manifest.get("quantization"),
                tensor_parallel_size=manifest["tensor_parallel_size"],
            )
        )
    with evidence_stage("native"):
        native = _native(path, bundle, tmp_path / "geometry")
    mark_loaded()
    with evidence_stage("reference"):
        reference = _reference(snapshot, path, monkeypatch)
    with evidence_stage("compare"):
        _compare(native, reference, tmp_path, case.get("limits"))
