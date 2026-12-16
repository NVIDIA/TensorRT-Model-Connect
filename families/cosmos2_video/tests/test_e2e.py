# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned Cosmos Predict2 video parity through the native SDK and CLI."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_enabled, evidence_stage, record_evidence

FAMILY = "cosmos2_video"
TASKS = frozenset({"initial_image_text_to_video"})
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


def _record_comparison(tmp_path, label, native, reference, checks):
    """Retain the output pair and the result of already enforced comparisons."""
    if not evidence_enabled():
        return
    import numpy as np

    paths = []
    try:
        for role, value in (("native", native), ("reference", reference)):
            if isinstance(value, np.ndarray):
                path = tmp_path / f"{label}-{role}.npz"
                np.savez_compressed(path, output=value)
            else:
                path = tmp_path / f"{label}-{role}.json"
                path.write_text(json.dumps(value, ensure_ascii=False) + "\n", encoding="utf-8")
            paths.append(path)
    except OSError as error:
        record_evidence("diagnostics", {"artifact_write_error": str(error)})
        paths = [None, None]
    record_evidence(
        "reference_comparison",
        {
            "label": label,
            "scope": "independent_reference",
            "enforced": True,
            "native": paths[0],
            "reference": paths[1],
            "checks": [dict({"scope": "independent_reference"}, **check) for check in checks],
        },
    )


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


def _checkpoint_identity(manifest: dict, directory: Path) -> dict:
    # An arbitrary override can establish parity, but cannot establish a Hub revision.
    override = os.environ.get(f"TRTMC_{FAMILY.upper()}_MODEL_DIR")
    return {
        "repo_id": manifest["hf_id"],
        "revision": None if override else manifest["hf_revision"],
        "directory": str(directory.resolve()),
        "provenance": "unverified_local_override" if override else "pinned_hub_snapshot",
        "precision": manifest["precision"],
    }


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
    with evidence_stage("runtime"):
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
            check=False,
            capture_output=True,
            text=True,
            env=env,
            timeout=int(case.get("runtime_timeout_s", 3600)),
        )
        record_evidence(
            "native_process",
            {
                "argv": completed.args,
                "stdout": (completed.stdout or "")[-4096:],
                "stderr": (completed.stderr or "")[-16384:],
                "returncode": completed.returncode,
            },
        )
        assert completed.returncode == 0, completed.stderr + completed.stdout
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


def _reference(directory, pixels, gaussian, case, guidance, manifest):
    """Run the original pipeline with its pinned guardrail assets, fully offline."""
    import sys
    import tempfile

    import numpy as np
    from huggingface_hub import snapshot_download

    # The upstream guardrail resolves fixed repository names at their default
    # revision. Give its child process private aliases to declared, pinned
    # snapshots rather than modifying the shared cache or following a live ref.
    with tempfile.TemporaryDirectory(prefix="cosmos2-reference-") as temporary:
        temporary = Path(temporary)
        cache = temporary / "hub"
        for dependency in manifest["hf_dependencies"]:
            revision = dependency["revision"]
            pinned = Path(
                snapshot_download(dependency["repo_id"], revision=revision, local_files_only=True)
            )
            assert pinned.name == revision
            repository = cache / ("models--" + dependency["repo_id"].replace("/", "--"))
            snapshots = repository / "snapshots"
            snapshots.mkdir(parents=True)
            (snapshots / revision).symlink_to(pinned, target_is_directory=True)
            refs = repository / "refs"
            refs.mkdir()
            (refs / "main").write_text(revision, encoding="utf-8")
        operands = temporary / "operands.npz"
        np.savez(operands, pixels=pixels, gaussian=gaussian)
        config = temporary / "case.json"
        config.write_text(json.dumps(case), encoding="utf-8")
        output = temporary / "reference.npy"
        env = dict(
            os.environ,
            HF_HOME=str(temporary / "hf-home"),
            HF_HUB_CACHE=str(cache),
            HUGGINGFACE_HUB_CACHE=str(cache),
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
        )
        completed = subprocess.run(
            [
                sys.executable,
                str(TEST_ROOT / "reference.py"),
                str(directory),
                str(operands),
                str(config),
                str(guidance),
                str(output),
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=3600,
        )
        assert completed.returncode == 0, completed.stderr[-16384:] + completed.stdout[-4096:]
        return np.load(output, allow_pickle=False)


def _preview(values, path):
    if not evidence_enabled():
        return None
    import numpy as np
    from PIL import Image

    try:
        frames = [
            Image.fromarray(np.round(values * 255).clip(0, 255).astype(np.uint8)[i])
            for i in range(5)
        ]
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=63, loop=0)
    except Exception as error:
        record_evidence("preview_error", {"error": str(error), "complete": False})
        return None
    return path


def _executed_manifest(manifest):
    actual = dict(manifest)
    if os.environ.get(f"TRTMC_{FAMILY.upper()}_MODEL_DIR"):
        actual.pop("hf_revision", None)
        actual["checkpoint_provenance"] = "unverified_local_override"
    return actual


def _validate_video_pair(tmp_path, label, native, reference):
    import numpy as np

    shape_ok = native.shape == reference.shape == (5, 128, 128, 3)
    finite = bool(np.isfinite(native).all() and np.isfinite(reference).all())
    if not shape_ok or not finite:
        _record_comparison(
            tmp_path,
            label,
            native,
            reference,
            [
                dict(
                    name="video_shape",
                    scope="contract",
                    actual=shape_ok,
                    operator="==",
                    expected=True,
                    passed=shape_ok,
                ),
                dict(
                    name="finite",
                    scope="contract",
                    actual=finite,
                    operator="==",
                    expected=True,
                    passed=finite,
                ),
            ],
        )
    assert shape_ok, f"Video shapes must be (5,128,128,3): {native.shape}, {reference.shape}"
    assert finite, "Video operands must be finite"


def _video_metrics(tmp_path, label, native, reference):
    import numpy as np

    _validate_video_pair(tmp_path, label, native, reference)
    error = np.abs(native.astype(np.float64) - reference)
    return float(error.max()), float(-10 * np.log10(max(float(np.mean(error**2)), 1e-30)))


def test_official_checkpoint_e2e(case_name, tmp_path):
    import numpy as np
    from PIL import Image

    _, manifest, case = CASES[case_name]
    record_evidence(
        "inputs",
        {"manifest": _executed_manifest(manifest), "requested_recipe": manifest, "case": case},
    )
    record_evidence(
        "thresholds", {"max_abs_error": case["max_abs_error"], "min_psnr_db": case["min_psnr_db"]}
    )
    directory = _model_dir(manifest)
    record_evidence("checkpoint", _checkpoint_identity(manifest, directory))
    binary, runtime_root = _runtime()
    build_root = _required_path(os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR")
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        subprocess.run(
            [
                "cmake",
                "--build",
                str(build_root),
                "--parallel",
                "2",
                "--target",
                "test_cosmos2_video_noise",
                "test_cosmos2_video_sdk_cpp",
            ],
            check=True,
        )
        _build(directory, bundle, manifest)
    record_evidence("bundle", {"path": str(bundle), "manifest": manifest})
    yy, xx = np.mgrid[:128, :128]
    pixels = np.stack([xx * 2, yy * 2, (xx + yy) % 256], axis=-1).astype(np.uint8)
    image = tmp_path / "conditioning.png"
    Image.fromarray(pixels).save(image)
    raw = tmp_path / "conditioning.u8"
    pixels.tofile(raw)
    record_evidence("inputs", {"image": image})
    replay = tmp_path / "gaussian.f32"
    subprocess.run(
        [
            str(build_root / "test_cosmos2_video_noise"),
            str(2 * 16 * 2 * 16 * 16),
            str(case["seed"]),
            str(replay),
        ],
        check=True,
    )
    noise = np.fromfile(replay, dtype=np.float32)
    assert noise.size == 2 * 16 * 2 * 16 * 16 and np.isfinite(noise).all()
    record_evidence(
        "inputs",
        {
            "gaussian": replay,
            "randomness": "identical C++ Gaussian operands replayed into reference",
        },
    )
    combinations = (
        (steps, guidance)
        for steps in sorted({case["num_steps"], 4})
        for guidance in case["guidance_scales"]
    )
    for index, (steps, guidance) in enumerate(combinations):
        validation_case = dict(case, num_steps=steps)
        record_evidence("inputs", {"num_steps": steps, "guidance_scale": guidance})
        output = tmp_path / f"sdk-{index}.f32"
        with evidence_stage("runtime"):
            completed = subprocess.run(
                [
                    str(build_root / "test_cosmos2_video_sdk_cpp"),
                    str(bundle),
                    str(runtime_root),
                    str(raw),
                    "128",
                    "128",
                    str(case["seed"]),
                    str(steps),
                    str(output),
                    case["prompt"],
                    str(guidance),
                ],
                capture_output=True,
                text=True,
                timeout=3600,
            )
            record_evidence(
                "native_process",
                {
                    "argv": completed.args,
                    "returncode": completed.returncode,
                    "stdout": completed.stdout,
                    "stderr": completed.stderr[-16384:],
                },
            )
            assert completed.returncode == 0, completed.stderr
        native = np.fromfile(output, dtype=np.float32)
        if native.size == 5 * 128 * 128 * 3:
            native = native.reshape(5, 128, 128, 3)
        with evidence_stage("reference"):
            reference = _reference(directory, pixels, noise, validation_case, guidance, manifest)
        with evidence_stage("comparison"):
            max_abs, psnr = _video_metrics(tmp_path, f"guidance-{index}", native, reference)
        checks = [
            dict(
                name="max_abs_error",
                actual=max_abs,
                operator="<=",
                expected=case["max_abs_error"],
                passed=max_abs <= case["max_abs_error"],
            ),
            dict(
                name="psnr_db",
                actual=psnr,
                operator=">=",
                expected=case["min_psnr_db"],
                passed=psnr >= case["min_psnr_db"],
            ),
        ]
        _record_comparison(tmp_path, f"guidance-{index}", native, reference, checks)
        record_evidence("native", {"video": _preview(native, tmp_path / f"native-{index}.gif")})
        record_evidence(
            "reference",
            {
                "video": _preview(reference, tmp_path / f"reference-{index}.gif"),
                "source": "official Diffusers components and FlowMatchEulerDiscreteScheduler; identical image, text and Gaussian operands",
            },
        )
        with evidence_stage("comparison"):
            assert native.shape == reference.shape
            assert np.isfinite(native).all() and np.isfinite(reference).all()
            assert max_abs <= case["max_abs_error"]
            assert psnr >= case["min_psnr_db"]
        payload = _run_json(
            binary,
            runtime_root,
            bundle,
            validation_case,
            "generate-video",
            "--image",
            str(image),
            "--prompt",
            case["prompt"],
            "--output",
            str(tmp_path / f"cli-{index}"),
            "--seed",
            str(case["seed"]),
            "--num-steps",
            str(steps),
            "--guidance-scale",
            str(guidance),
        )
        pngs = np.stack([np.asarray(Image.open(path).convert("RGB")) for path in payload["frames"]])
        with evidence_stage("comparison"):
            assert payload["conditioned_prefix_frames"] == 1
            assert pngs.shape == native.shape
            assert np.max(np.abs(pngs.astype(np.float32) / 255 - native)) <= 1 / 255 + 1e-7


def test_native_unigram_tokenizer(case_name, tmp_path):
    from tokenizers import Tokenizer

    _, manifest, _ = CASES[case_name]
    directory = _model_dir(manifest)
    tokenizer_path = directory / "tokenizer" / "tokenizer.json"
    serialized = json.loads(tokenizer_path.read_text())
    assert serialized["model"]["byte_fallback"] is False
    reference = Tokenizer.from_file(str(tokenizer_path))
    texts = ["\U0010fffd", "\U0010fffd\U0010fffd", "\U0010fffda\U0010fffd", "a normal prompt"]
    build_dir = _required_path(os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR")
    subprocess.run(
        [
            "cmake",
            "--build",
            str(build_dir),
            "--parallel",
            "2",
            "--target",
            "test_cosmos2_video_tokenizer",
        ],
        check=True,
    )
    completed = subprocess.run(
        [str(build_dir / "test_cosmos2_video_tokenizer"), str(tokenizer_path)],
        input=json.dumps(texts),
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout) == [reference.encode(text).ids for text in texts]
