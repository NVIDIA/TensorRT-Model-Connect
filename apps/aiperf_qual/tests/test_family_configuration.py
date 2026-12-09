# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path

from trtmc_aiperf_qual import absolute, gold_metrics
from trtmc_aiperf_qual.config import Environment
from trtmc_aiperf_qual.services import _serve_env, build_env

REPOSITORY = Path(__file__).resolve().parents[3]


def test_remote_code_cache_is_writable_beside_the_owned_hub_cache(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_MODULES_CACHE", raising=False)
    env = Environment({"repo": str(REPOSITORY), "hf_hub_cache": str(tmp_path / "hf-hub")})
    assert _serve_env(env)["HF_MODULES_CACHE"] == str(tmp_path / "hf-modules")
    monkeypatch.setenv("HF_MODULES_CACHE", str(tmp_path / "explicit"))
    assert _serve_env(env)["HF_MODULES_CACHE"] == str(tmp_path / "explicit")


def test_serve_env_extends_the_environment_of_servers_and_builds():
    env = Environment({"repo": str(REPOSITORY), "serve_env": {"LD_PRELOAD": "/opt/cudnn/libcudnn.so.9", "RETRIES": 2},
                       "build_env": {"BUILD_ONLY": "1"}})
    assert {key: _serve_env(env)[key] for key in ("LD_PRELOAD", "RETRIES")} == {
        "LD_PRELOAD": "/opt/cudnn/libcudnn.so.9", "RETRIES": "2"}
    assert {key: build_env(env)[key] for key in ("LD_PRELOAD", "BUILD_ONLY")} == {
        "LD_PRELOAD": "/opt/cudnn/libcudnn.so.9", "BUILD_ONLY": "1"}
    assert "BUILD_ONLY" not in _serve_env(env)


def test_builds_find_native_libraries_in_the_runtime_build_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("CMAKE_PREFIX_PATH", f"/opt/sdk{os.pathsep}{tmp_path / 'runtime'}")
    env = Environment({"repo": str(REPOSITORY), "runtime_root": str(tmp_path / "runtime")})
    assert build_env(env)["CMAKE_PREFIX_PATH"] == f"{tmp_path / 'runtime'}{os.pathsep}/opt/sdk"
    assert _serve_env(env)["CMAKE_PREFIX_PATH"] == f"/opt/sdk{os.pathsep}{tmp_path / 'runtime'}"  # servers unchanged
    monkeypatch.delenv("CMAKE_PREFIX_PATH")
    assert build_env(env)["CMAKE_PREFIX_PATH"] == str(tmp_path / "runtime")
    assert "CMAKE_PREFIX_PATH" not in build_env(Environment({"repo": str(REPOSITORY)}))


def mask(values, height=2, width=2):
    return {"height": height, "width": width, "mask": values}


def test_binary_mask_parity_requires_valid_dimensions_labels_and_foreground_overlap():
    compare = gold_metrics.PARITY["mask_parity"]
    gate = {"min_mask_iou": 0.9}
    native = mask([0, 1, 1, 0])
    assert compare(native, native, gate)[0] is True
    assert compare(mask([0, 1, 0, 0]), native, gate)[0] is False
    assert compare(mask([0, 1, 1, 0], 1, 4), native, gate)[0] is False
    assert compare(mask([0, 2, 1, 0]), native, gate)[0] is False
    assert compare(mask([0, float("nan"), 1, 0]), native, gate)[0] is False
    assert compare(mask([0, 1]), native, gate)[0] is None
    assert compare(None, native, gate)[0] is None
    empty = mask([0, 0, 0, 0])
    assert compare(empty, empty, gate)[0] is True


def test_mask_conversion_judges_every_pair_and_keeps_native_failures_as_errors():
    item = {"suite": "binary-masks", "metric": "mask_parity", "gate": {"min_mask_iou": 0.9}}
    problems = [{"sample_id": "first"}, {"sample_id": "second"}]
    native = {"observations": {"greedy": {0: mask([0, 1, 1, 0]), 1: mask([1, 0, 0, 1])}}, "exit": {}}
    assert absolute.judge(item, problems, native, native)["status"] == "pass"
    failed = {"observations": {"greedy": {0: mask([0, 1, 1, 0]), 1: mask([0, 0, 0, 0])}}, "exit": {}}
    result = absolute.judge(item, problems, failed, native)
    assert result["status"] == "fail" and result["passed"] == 1
    assert result["failures"][0]["sample_id"] == "second"
    missing = {"observations": {"greedy": {0: mask([0, 1, 1, 0])}}, "exit": {}}
    assert absolute.judge(item, problems, native, missing)["status"] == "error"


def test_musicgen_clears_default_tts_supplementary_check():
    from trtmc_aiperf_qual import models

    env = Environment({"repo": str(REPOSITORY)})
    for profile in ("musicgen-medium-fp32", "musicgen-medium-fp16"):
        resolved = models.resolve_model(profile, env)
        assert [item["suite"] for item in resolved["absolute"]] == ["musicgen-prompt-parity"]
        assert resolved["supplementary"] == []


def test_precision_siblings_inherit_highest_precision_model_configs():
    from trtmc_aiperf_qual import models

    env = Environment({"repo": str(REPOSITORY)})
    for profile in ("qwen2.5-omni-7b-text-fp32", "qwen2.5-omni-7b-text", "qwen2.5-omni-7b-text-fp8"):
        resolved = models.resolve_model(profile, env)
        assert resolved["reference"]["requirements"] == "families/qwen2_5_omni/requirements.txt"
    for profile in ("gemma-3n-e4b-fp32", "gemma-3n-e4b-bf16", "gemma-3n-e4b-fp8"):
        resolved = models.resolve_model(profile, env)
        assert resolved["reference"]["requirements"] == "families/gemma3n/requirements.txt"
    for profile in ("all-mpnet-base-v2-bf16", "all-mpnet-base-v2", "all-mpnet-base-v2-fp8"):
        resolved = models.resolve_model(profile, env)
        assert [item["suite"] for item in resolved["absolute"]] == ["stsb", "scifact-retrieval"]
    for profile in ("bge-small-en-v1.5-bf16", "bge-small-en-v1.5"):
        resolved = models.resolve_model(profile, env)
        assert [item["suite"] for item in resolved["absolute"]] == ["stsb", "scifact-retrieval"]


def test_newly_configured_family_environments_and_exclusions():
    from trtmc_aiperf_qual import models, selection

    env = Environment({"repo": str(REPOSITORY)})
    t5gemma2 = models.resolve_model("t5gemma-2-1b-1b", env)
    assert t5gemma2["reference"]["requirements"] == "families/t5gemma2/requirements.txt"
    assert t5gemma2["candidate"]["max_sequence_length"] == 512

    kimi = models.resolve_model("kimi-linear-48b-fp16", env)
    assert kimi["reference"]["requirements"] == "families/kimi_linear/requirements.txt"
    assert kimi["reference"]["trust_remote_code"] is True

    assert models.resolve_model("qianfan-ocr-bf16", env)["reference"]["requirements"] == "families/qianfan_ocr/requirements.txt"
    assert models.resolve_model("mellum2.1-12b-thinking", env)["reference"]["requirements"] == "families/mellum/requirements.txt"
    assert models.resolve_model("llava-next-mistral-7b", env)["reference"]["options"]["processor_kwargs"] == {"use_fast": False}

    excluded = {p.name: p.source for p in selection.catalog(REPOSITORY) if p.excluded}
    for name in ("mpt-tiny-random-fp32", "minimax-m2.5-fp32", "nemotron-bolt-74b-prepared", "qwen38-flash-next-nvfp4"):
        assert excluded[name] == selection.EXCLUSIONS_SOURCE


def test_swin2sr_full_resolution_parity_checker(tmp_path):
    import numpy as np
    from PIL import Image

    gate = {
        "checker": "families.swin2sr.reference.validation:check_super_resolution_parity",
        "keep_artifacts": True,
        "max_sample_error": 2,
        "sample_mse": 0.1,
    }
    compare = gold_metrics.PARITY["family_parity"]
    ref = np.linspace(0.0, 1.0, 16 * 16 * 3, dtype=np.float32).reshape(16, 16, 3)
    ref_path = tmp_path / "native.npy"
    np.save(ref_path, ref)
    native = {"artifact": str(ref_path)}

    cand_dir = tmp_path / "cand"
    cand_dir.mkdir()
    rgb = np.floor(ref * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(rgb).save(cand_dir / "output.0.0.png")
    candidate = {"artifact_directory": str(cand_dir), "image_artifacts": ["output.0.0.png"]}
    assert compare(candidate, native, gate)[0] is True

    # Single-pixel +/-1 rounding stays inside both max_sample_error and MSE bounds.
    rounded = rgb.copy()
    rounded[0, 0, 0] = min(int(rounded[0, 0, 0]) + 1, 255)
    Image.fromarray(rounded).save(cand_dir / "rounded.png")
    assert compare({"artifact_directory": str(cand_dir), "image_artifacts": ["rounded.png"]}, native, gate)[0] is True

    # A 4-count pixel error fails max_sample_error.
    drifted = rgb.copy()
    drifted[0, 0, 0] = min(int(drifted[0, 0, 0]) + 4, 255)
    Image.fromarray(drifted).save(cand_dir / "drifted.png")
    assert compare({"artifact_directory": str(cand_dir), "image_artifacts": ["drifted.png"]}, native, gate)[0] is False

    # Uniform 1-count drift across the whole image fails MSE (1.0 > 0.1) even within max_sample_error.
    shifted = np.where(rgb < 255, rgb + 1, rgb - 1).astype(np.uint8)
    Image.fromarray(shifted).save(cand_dir / "shifted.png")
    assert compare({"artifact_directory": str(cand_dir), "image_artifacts": ["shifted.png"]}, native, gate)[0] is False

    # Shape mismatch is a numerical failure; missing artifact is missing evidence (None).
    Image.fromarray(rgb[:8, :8]).save(cand_dir / "small.png")
    assert compare({"artifact_directory": str(cand_dir), "image_artifacts": ["small.png"]}, native, gate)[0] is False
    assert compare({"artifact_directory": str(cand_dir), "image_artifacts": ["absent.png"]}, native, gate)[0] is None
    assert compare(candidate, {"artifact": str(tmp_path / "absent.npy")}, gate)[0] is None


def test_marigold_appearance_parity_checker_and_inputs(tmp_path):
    import base64
    import json
    import subprocess
    import sys
    import numpy as np
    from PIL import Image

    completed = subprocess.run(
        [sys.executable, str(REPOSITORY / "families/marigold/reference/inputs.py"), "--count", "6",
         "--output", str(tmp_path / "inputs")],
        capture_output=True, text=True, check=True,
    )
    items = json.loads(completed.stdout.strip().splitlines()[-1])
    assert len(items) == 6
    assert [item["request"]["output"] for item in items] == [
        "albedo", "roughness", "metallicity", "albedo", "roughness", "metallicity",
    ]
    for item in items:
        req = item["request"]
        assert req["prompt"] == ""
        assert "seed" not in req
        assert req["num_steps"] == 4
        latent_bytes = base64.b64decode(req["initial_latents_path"]["$file"]["b64"])
        assert len(latent_bytes) == 1 * 8 * (384 // 8) * (640 // 8) * 4

    gate = {
        "checker": "families.marigold.reference.validation:check_marigold_appearance_parity",
        "keep_artifacts": True,
        "min_psnr_db": 40.0,
    }
    compare = gold_metrics.PARITY["family_parity"]
    ref = np.linspace(0.0, 1.0, 16 * 16 * 3, dtype=np.float32).reshape(16, 16, 3)
    ref_path = tmp_path / "native.npy"
    np.save(ref_path, ref)
    native = {"artifact": str(ref_path)}

    cand_dir = tmp_path / "cand"
    cand_dir.mkdir()
    Image.fromarray(np.floor(ref * 255.0 + 0.5).astype(np.uint8)).save(cand_dir / "output.0.0.png")
    candidate = {"artifact_directory": str(cand_dir), "image_artifacts": ["output.0.0.png"]}
    assert compare(candidate, native, gate)[0] is True

    # Corrupted map fails the 40 dB PSNR floor.
    Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)).save(cand_dir / "zeros.png")
    assert compare({"artifact_directory": str(cand_dir), "image_artifacts": ["zeros.png"]}, native, gate)[0] is False
    assert compare({"artifact_directory": str(cand_dir), "image_artifacts": ["missing.png"]}, native, gate)[0] is None


def test_keep_artifacts_attaches_artifact_directory_to_gold_observations(tmp_path, monkeypatch):
    import json

    class _FakeRun:
        exit_code = 0

        def raw_records(self):
            return [{
                "status": 200,
                "payload": {"request": {"prompt": ""}},
                "responses": [{"text": json.dumps({
                    "id": "req-1",
                    "trtmc_observation": {"image_artifacts": ["output.0.0.png"]},
                    "trtmc_timing": {"model_call_ms": 1.5},
                })}],
            }]

    monkeypatch.setattr(absolute, "run_aiperf", lambda *_args, **_kwargs: _FakeRun())
    service = {"url": "http://127.0.0.1:9999", "records": str(tmp_path / "records.jsonl")}
    model = {"operation": "generate_image"}
    item = {"suite": "sr", "gate": {"keep_artifacts": True}}
    problems = [{"request": {"prompt": ""}, "request_sha": absolute.request_sha({"prompt": ""})}]
    side = absolute._suite_side(Environment({}), service, model, item, problems, tmp_path / "run", capacity=False)
    assert side["observations"]["greedy"][0]["artifact_directory"] == str(tmp_path / "scratch" / "req-1")
