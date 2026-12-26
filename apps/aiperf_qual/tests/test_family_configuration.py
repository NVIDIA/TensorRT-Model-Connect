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


def test_family_examples_build_the_expected_requests_from_manifest_records(tmp_path):
    import hashlib
    import json
    from trtmc_aiperf_qual.suites import build_suite
    from trtmc_aiperf_qual.models import resolve_model

    environment = Environment(
        {"repo": str(REPOSITORY), "data_root": str(tmp_path), "media_root": str(tmp_path)}
    )
    for path in (REPOSITORY / "families").glob("*/tests/qualification_profiles.json"):
        for case in json.loads(path.read_text()):
            if "record_example" not in case:
                continue
            example = case["record_example"]
            model = resolve_model(case["model"], environment)
            suite = next(
                item for item in model["absolute"] if item["suite"] == example["absolute_suite"]
            )
            definition = suite["suite_definition"]
            source = definition["source"]
            manifest = tmp_path / "record-example.json"
            manifest.write_text(json.dumps({source["records"]: [example["row"]]}))
            (sample,) = build_suite(
                {
                    **definition,
                    "source": {
                        **source,
                        "path": manifest.name,
                        "sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                    },
                    "selection": {"method": "first", "count": 1},
                },
                environment,
            ).samples
            assert sample["label"] == example["label"]
            assert sample["request"] == {**definition["request"], **example["request"]}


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


def test_order_timings_passes_reference_python_for_family_inputs_suite(tmp_path, monkeypatch):
    from trtmc_aiperf_qual import runner

    seen = {}

    def fake_build_suite(definition, _env):
        seen["source"] = dict(definition["source"])
        raise RuntimeError("stop after build_suite")

    monkeypatch.setattr(runner, "reference_python", lambda _env, _model: "/fake/ref/bin/python")
    monkeypatch.setattr(runner, "build_suite", fake_build_suite)
    model = {
        "model": "marigold-iid-appearance-v1-1",
        "performance": {
            "max_ci_percent": 5,
            "suite": {
                "suite": "marigold-first",
                "version": 1,
                "source": {"kind": "family_inputs", "module": "families/marigold/reference/inputs.py"},
                "selection": {"method": "first", "count": 1},
            },
        },
    }
    result = runner.order_check(Environment({"repo": str(REPOSITORY)}), model, tmp_path)
    assert seen["source"]["python"] == "/fake/ref/bin/python"
    assert result["status"] == "unresolved"


def test_openpi_and_isaac_groot_profiles_resolve_live_reference_qualification():
    from trtmc_aiperf_qual import models, selection

    env = Environment({"repo": str(REPOSITORY)})
    catalog = {p.name: p for p in selection.catalog(REPOSITORY)}

    for name, policy, prepare, module in (
        ("pi05-openpi-libero-fp16", "pi05_libero",
         "families/lerobot_pi05/reference/prepare_openpi_libero.py",
         "families/lerobot_pi05/reference/openpi_libero_inputs.py"),
        ("pi05-openpi-droid-fp16", "pi05_droid",
         "families/lerobot_pi05/reference/prepare_openpi_droid.py",
         "families/lerobot_pi05/reference/openpi_droid_inputs.py"),
    ):
        assert catalog[name].excluded is None
        resolved = models.resolve_model(name, env)
        assert resolved["reference"]["adapter"] == "families/lerobot_pi05/reference/openpi_adapter.py"
        assert resolved["reference"]["prepare"] == prepare
        assert "families/lerobot_pi05/openpi.py" in resolved["reference"]["prepare_inputs"]
        assert resolved["reference"]["options"]["openpi_policy"] == policy
        assert resolved["reference"]["precision"] == "fp32"
        assert resolved["reference"]["timing_precision"] == "fp32"
        assert resolved["absolute"][0]["suite_definition"]["source"]["module"] == module
        assert resolved["performance"]["suite"]["source"]["module"] == module

    assert catalog["groot-n17-isaac-libero10-fp16"].excluded is None
    groot = models.resolve_model("groot-n17-isaac-libero10-fp16", env)
    assert groot["candidate"]["model_directory"] == "trtmc-reference/isaac-libero10-root"
    assert groot["reference"]["model_directory"] == "trtmc-reference/isaac-libero10-root/isaac-libero10"
    assert groot["reference"]["adapter"] == "families/lerobot_groot/reference/isaac_adapter.py"
    assert groot["reference"]["prepare"] == "families/lerobot_groot/reference/prepare_isaac.py"
    assert groot["reference"]["precision"] == "fp32"
    assert groot["reference"]["timing_precision"] == "fp32"
    assert "gripper_component" not in groot["absolute"][0]["gate"]
    assert groot["absolute"][0]["suite_definition"]["source"]["module"] == "families/lerobot_groot/reference/isaac_inputs.py"
    assert groot["performance"]["suite"]["source"]["module"] == "families/lerobot_groot/reference/isaac_inputs.py"


def test_batch3_text_to_image_profiles_resolve_without_unstated_defaults():
    from trtmc_aiperf_qual import models, selection

    env = Environment({"repo": str(REPOSITORY)})
    catalog = {p.name: p for p in selection.catalog(REPOSITORY)}
    cases = (
        ("auraflow-v03-768", "families/aura_flow/reference/adapter.py", "fp32",
         "families/aura_flow/reference/inputs.py"),
        ("cogview4-6b", "families/cogview4/reference/adapter.py", "bf16",
         "families/cogview4/reference/inputs.py"),
        ("glm-image", "families/glm_image/reference/adapter.py", "bf16",
         "families/glm_image/reference/inputs.py"),
        ("hunyuandit-distilled-1024", "families/hunyuandit/reference/adapter.py", "bf16",
         "families/hunyuandit/reference/inputs.py"),
        ("dit-xl-2-256-fp32", "families/dit/reference/adapter.py", "fp32",
         "families/dit/reference/inputs.py"),
        ("dit-xl-2-256-fp16", "families/dit/reference/adapter.py", "fp32",
         "families/dit/reference/inputs.py"),
        ("dit-xl-2-256-bf16", "families/dit/reference/adapter.py", "fp32",
         "families/dit/reference/inputs.py"),
    )
    for name, adapter, precision, module in cases:
        assert catalog[name].excluded is None, f"{name} unexpectedly excluded: {catalog[name].excluded}"
        resolved = models.resolve_model(name, env)
        assert resolved["reference"]["adapter"] == adapter
        assert resolved["reference"]["precision"] == precision
        if name in ("glm-image", "hunyuandit-distilled-1024"):
            assert [check["entry"] for check in resolved["supplementary"]] == ["vbench-objects"]
            assert resolved["supplementary"][0]["metric"] == "clip_t"
        else:
            assert resolved["supplementary"] == []
        assert resolved["absolute"][0]["metric"] == "family_parity"
        assert resolved["absolute"][0]["gate"]["keep_artifacts"] is True
        assert resolved["absolute"][0]["suite_definition"]["source"]["module"] == module
        assert resolved["performance"]["suite"]["source"]["module"] == module


def test_batch4a_nonmlm_profiles_resolve_supported_reference_adapters():
    from trtmc_aiperf_qual import models, selection

    env = Environment({"repo": str(REPOSITORY)})
    catalog = {p.name: p for p in selection.catalog(REPOSITORY)}
    cases = (
        ("prompt-depth-anything-vits-no-prompt", "families/prompt_depth_anything/reference/adapter.py", "depth_parity"),
        ("xcodec-hubert-general", "families/xcodec/reference/adapter.py", "family_parity"),
        ("univnet-dev", "families/univnet/reference/adapter.py", "family_parity"),
    )
    for name, adapter, metric in cases:
        assert catalog[name].excluded is None, f"{name} unexpectedly excluded: {catalog[name].excluded}"
        resolved = models.resolve_model(name, env)
        assert resolved["reference"]["backend"] == "reference"
        assert resolved["reference"]["adapter"] == adapter
        assert resolved["absolute"][0]["metric"] == metric


def test_batch4b_mlm_profiles_resolve_supported_reference_adapters():
    from trtmc_aiperf_qual import models, selection

    env = Environment({"repo": str(REPOSITORY)})
    catalog = {p.name: p for p in selection.catalog(REPOSITORY)}
    cases = (
        ("xlm-en-2048", "families/xlm/reference/adapter.py"),
        ("language-perceiver", "families/perceiver/reference/adapter.py"),
        ("yoso-4096", "families/yoso/reference/adapter.py"),
        ("mra-base-512-4", "families/mra/reference/adapter.py"),
        ("nystromformer-512", "families/nystromformer/reference/adapter.py"),
        ("roc-bert-base-zh", "families/roc_bert/reference/adapter.py"),
        ("neomme-260m-fp32", "families/neomme/reference/adapter.py"),
        ("peptideclm-23m-all", "families/roformer/reference/adapter.py"),
        ("peptideclm-23m-all-fp16", "families/roformer/reference/adapter.py"),
        ("peptideclm-23m-all-bf16", "families/roformer/reference/adapter.py"),
    )
    for name, adapter in cases:
        assert catalog[name].excluded is None, f"{name} unexpectedly excluded: {catalog[name].excluded}"
        resolved = models.resolve_model(name, env)
        assert resolved["reference"]["backend"] == "reference"
        assert resolved["reference"]["adapter"] == adapter
        assert resolved["absolute"][0]["metric"] == "vector_parity"


def test_batch5_vision_features_and_auraflow_bf16_resolve_supported_adapters():
    from trtmc_aiperf_qual import models, selection

    env = Environment({"repo": str(REPOSITORY)})
    catalog = {p.name: p for p in selection.catalog(REPOSITORY)}
    cases = (
        ("auraflow-v03-768-bf16", "families/aura_flow/reference/adapter.py", "family_parity"),
        ("hiera-tiny-224", "families/hiera/reference/adapter.py", "vector_parity"),
        ("glpn-kitti-fp32", "families/glpn/reference/adapter.py", "family_parity"),
        ("sam-hq-base-image-features", "families/sam_hq/reference/adapter.py", "family_parity"),
        ("superpoint-dense-grayscale", "families/superpoint/reference/adapter.py", "family_parity"),
    )
    for name, adapter, metric in cases:
        assert catalog[name].excluded is None, f"{name} unexpectedly excluded: {catalog[name].excluded}"
        resolved = models.resolve_model(name, env)
        assert resolved["reference"]["backend"] == "reference"
        assert resolved["reference"]["adapter"] == adapter
        assert resolved["absolute"][0]["metric"] == metric
