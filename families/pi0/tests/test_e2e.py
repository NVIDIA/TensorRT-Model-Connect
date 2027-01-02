# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run one recorded Koch observation through the public action-chunk SDK."""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.bundle_writer import BundleWriter
from tools.e2e_evidence import evidence_stage, record_evidence


ROOT = Path(__file__).resolve().parent
MANIFESTS = {
    manifest["testcases"][0]["name"]: manifest
    for manifest in (json.loads(path.read_text(encoding="utf-8")) for path in sorted((ROOT / "manifests").glob("*.json")))
}
_REFERENCE_SOURCE = "LeRobot 7e241bd630a3719a56157a497ce5d08f244784f1 (PyTorch FP32)"
_SHAPE = (50, 6)


def _option_values(config, option):
    return {item.strip() for value in config.getoption(option) or []
            for item in value.split(",") if item.strip()}


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    models = _option_values(config, "--e2e-model")
    cases = _option_values(config, "--e2e-testcase")
    if models_file := config.getoption("--e2e-models-file"):
        models.update(line.strip() for line in Path(models_file).read_text(encoding="utf-8").splitlines()
                      if line.strip() and not line.lstrip().startswith("#"))
    selected = [
        name for name, manifest in MANIFESTS.items()
        if (not models or bool(models & {"pi0", manifest["name"], name})) and (not cases or name in cases)
    ]
    if models or cases:
        explicit_file = any(Path(arg.split("::", 1)[0]).resolve() == Path(__file__).resolve() for arg in config.args)
        family_named = not models or bool(models & ({"pi0"} | {m["name"] for m in MANIFESTS.values()} | set(MANIFESTS)))
        if not selected and (explicit_file or (models and family_named)):
            raise pytest.UsageError("The specified selectors do not select a Pi 0 testcase")
    args = [
        name if (models or cases) and name in selected
        else pytest.param(name, marks=pytest.mark.skip(reason="Pi 0 E2E was not selected"))
        for name in MANIFESTS
    ]
    metafunc.parametrize("case_name", args, ids=list(MANIFESTS))


def _staged_model(manifest, tmp_path):
    from huggingface_hub import snapshot_download

    snapshot = Path(snapshot_download(
        repo_id=manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True,
    ))
    tokenizer_file = next(asset["path"] for asset in manifest["external_files"] if asset["path"] == "tokenizer.model")
    if (snapshot / tokenizer_file).is_file():
        return snapshot
    asset_root = os.environ.get("TRTMC_PI0_MODEL_DIR")
    assert asset_root, "TRTMC_PI0_MODEL_DIR must identify the staged PaliGemma tokenizer"
    tokenizer = Path(asset_root) / tokenizer_file
    assert tokenizer.is_file(), "The pinned public PaliGemma tokenizer was not staged"
    overlay = tmp_path / "checkpoint"
    overlay.mkdir()
    for path in snapshot.iterdir():
        (overlay / path.name).symlink_to(path.resolve())
    (overlay / tokenizer_file).symlink_to(tokenizer.resolve())
    return overlay


def _preview(array):
    first = np.array2string(array[:4], precision=5, max_line_width=100)
    last = np.array2string(array[-1], precision=5)
    return f"Action chunk {array.shape[0]} × {array.shape[1]}\nFirst four rows\n{first}\nLast row\n{last}"


@pytest.mark.gpu
def test_pi0_action_chunk_e2e(case_name, tmp_path):
    manifest = MANIFESTS[case_name]
    inputs = manifest["testcases"][0]["inputs"]
    observation_path = ROOT / inputs["observation"]
    observation = json.loads(observation_path.read_text(encoding="utf-8"))
    prompt = observation["task"]
    images = {name: observation_path.parent / camera["file"] for name, camera in observation["cameras"].items()}
    state = tmp_path / "state.f32"
    np.asarray(observation["state"], dtype="<f4").tofile(state)
    record_evidence("inputs", {
        "prompt": prompt,
        "images": list(images.values()),
        "camera_names": list(images),
        "state": observation["state"],
        "starting_noise": np.fromfile(ROOT / inputs["noise"], dtype="<f4").reshape(50, 32),
        "frame": observation["frame"],
        "dataset": observation["dataset"],
    })

    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(
            model_dir=_staged_model(manifest, tmp_path), output_path=bundle, family="pi0",
            task=manifest["task"], precision=manifest["precision"],
            tensor_parallel_size=manifest["tensor_parallel_size"],
        ))

    build_dir = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    helper = build_dir / "test_pi0_sdk_cpp"
    assert helper.is_file(), f"Missing family proof target test_pi0_sdk_cpp at {helper}"
    output = tmp_path / "native.f32"
    command = [
        str(helper), "--bundle", str(bundle), "--runtime-root", str(runtime), "--state", str(state),
        "--text", prompt, "--noise", str(ROOT / inputs["noise"]), "--output", str(output),
        "--repeat", "10", "--check-rejections",
        "--tokenizer-golden", str(ROOT / "data/tokenizer-golden.json"),
    ]
    for name, path in images.items():
        command.extend(("--camera", f"{name}={path}"))
    environment = os.environ.copy()
    environment["LD_LIBRARY_PATH"] = ":".join(
        part for part in (str(runtime), environment.get("LD_LIBRARY_PATH")) if part
    )
    with evidence_stage("native"):
        run = subprocess.run(command, capture_output=True, text=True, env=environment, timeout=300, check=False)
        assert run.returncode == 0, run.stderr or run.stdout
        summary = json.loads(run.stdout)
        native_actions = np.fromfile(output, dtype="<f4").reshape(_SHAPE)
    reference_actions = np.fromfile(ROOT / inputs["reference"], dtype="<f4").reshape(_SHAPE)
    native_path = tmp_path / "native.npy"
    ref_path = tmp_path / "reference.npy"
    np.save(native_path, native_actions)
    np.save(ref_path, reference_actions)
    record_evidence("native", {"text": _preview(native_actions), "actions": native_actions, "data": native_path})
    record_evidence("reference", {
        "text": _preview(reference_actions), "actions": reference_actions,
        "data": ref_path, "implementation": _REFERENCE_SOURCE,
    })
    reference_prompt = json.loads((observation_path.parent / "prompt_tokens.json").read_text(encoding="utf-8"))
    assert summary["token_ids"] == reference_prompt["token_ids"]
    assert summary["token_mask"] == reference_prompt["token_mask"]
    assert (summary["rows"], summary["columns"]) == _SHAPE
    assert np.isfinite(native_actions).all() and np.isfinite(reference_actions).all()
    delta = np.abs(native_actions.astype(np.float64) - reference_actions)
    scale = np.linalg.norm(reference_actions.astype(np.float64))
    metrics = {"max_abs": float(delta.max()), "mean_abs": float(delta.mean()),
               "relative_l2": float(np.linalg.norm(delta) / scale)}
    # Calibration on this 300-value observation: the FP32 proof gave relative L2
    # 1.28e-5 and max abs 7.15e-6. FP16 builds on B200 and B300 gave relative L2
    # 0.013 to 0.035 and max abs 0.007 to 0.020. Skipping the final Euler update in
    # the independent FP32 reference gave relative L2 0.412 and max abs 0.311.
    limits = json.loads((ROOT / f"thresholds/{case_name}.json").read_text(encoding="utf-8"))[
        "threshold_overrides"
    ]
    checks = [
        {"name": name, "label": name, "scope": "independent_reference", "actual": value,
         "operator": "<=", "expected": limits[name], "passed": value <= limits[name]}
        for name, value in metrics.items()
    ]
    record_evidence("reference_comparison", {
        "label": "All steps and action dimensions", "scope": "independent_reference", "enforced": True,
        "native": native_path, "reference": ref_path, "checks": checks,
    })
    record_evidence("metrics", {
        **metrics, "wall_p95_ms": float(np.percentile(summary["wall_ms"], 95)),
        "load_ms": summary["load_ms"], "bundle_bytes": bundle.stat().st_size,
    })
    assert all(check["passed"] for check in checks), metrics
    rejections = {item["case"]: item for item in summary["rejections"]}
    expected_errors = {
        "unknown_camera": "does not accept a camera",
        "missing_camera": "requires at least one image",
        "duplicate_camera": "image names must be unique",
        "short_state": "state must have 6 values",
        "empty_text": "requires a non-empty instruction",
        "wrong_image_size": "must be 480x640x3",
    }
    assert set(rejections) == set(expected_errors)
    for case, expected_message in expected_errors.items():
        result = rejections[case]
        assert result["code"] == "2" and expected_message in result["message"], (case, result)

    # Not named *.bundle: the nightly perf step runs the bundles a passing
    # case leaves behind, and this one is invalid on purpose.
    malformed = tmp_path / "malformed-runtime.invalid"
    writer = BundleWriter(malformed)
    writer.set_header(family="pi0", task=manifest["task"], backend="trt")
    writer.add_bytes("runtime.json", b"{}\0unexpected")
    writer.finish()
    invalid_command = command.copy()
    invalid_command[invalid_command.index("--bundle") + 1] = str(malformed)
    invalid = subprocess.run(invalid_command, capture_output=True, text=True, env=environment,
                             timeout=30, check=False)
    assert invalid.returncode != 0 and "runtime.json contains a NUL byte" in invalid.stderr, invalid.stderr
