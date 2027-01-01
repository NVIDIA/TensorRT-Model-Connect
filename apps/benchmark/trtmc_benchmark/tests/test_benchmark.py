# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

import trtmc_benchmark.builder as benchmark_builder
from trtmc_benchmark.builder import BundleBuilder, _build_command
from trtmc_benchmark.catalog import (
    ManifestCatalog,
    default_manifest_root,
    resolve_case,
)
from trtmc_benchmark.cli import _load_data_requests, main
from trtmc_benchmark.metrics import reduce_metrics
from trtmc_benchmark.report import generate_collection_report
from trtmc_benchmark.service import BenchmarkService
from trtmc_benchmark.types import BenchmarkError
from trtmc_benchmark.worker import find_worker
from trtmc_benchmark.task_adapters import resolve_task_case


REPO = Path(__file__).resolve().parents[4]


def test_catalog_reads_family_owned_manifests_without_a_registry() -> None:
    entries = ManifestCatalog(REPO / "families").entries()
    assert {entry.family for entry in entries} == {
        path.name
        for path in (REPO / "families").iterdir()
        if path.is_dir() and not path.name.startswith("_")
    }
    distilgpt2 = next(entry for entry in entries if entry.name == "distilgpt2")
    assert distilgpt2.operation == "generate"
    assert distilgpt2.status == "ready"
    # Every family manifest validates against its family's build declaration.
    assert [(entry.name, entry.reason) for entry in entries if entry.status == "invalid"] == []


def test_case_resolves_current_task_and_manifest_fields(tmp_path: Path) -> None:
    model = ManifestCatalog(REPO / "families").resolve("distilgpt2")
    case = resolve_case(model, tmp_path / "model.bundle")
    assert case.operation == "generate"
    assert case.request["prompt"] == "Hello, I'm a language model"
    assert case.request["max_new_tokens"] == 12
    assert case.measurement.timing_scope == "public_task_call_wall"


@pytest.mark.parametrize("profile", ["nemotron-omni-nvfp4-text-image", "qwen35-moe-gptq-edge"])
def test_vision_language_catalog_case_carries_its_prompt_and_image(profile: str, tmp_path: Path) -> None:
    # AIPerf qualification prepares these bundles from the catalog case; without a prompt and an image the case
    # does not resolve and the build fails before it starts.
    case = resolve_case(ManifestCatalog(REPO / "families").resolve(profile), tmp_path / "model.bundle")
    assert case.request["prompt"]
    assert Path(case.request["image_path"]).is_file()


def _no_request_manifest(root: Path) -> Path:
    # An image-text testcase that states no prompt: preparing or listing its bundle needs no request.
    manifest = root / "families/example/tests/manifests/example.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({
        "name": "example", "hf_id": "owner/example", "bundle": "example.bundle", "family": "example",
        "task": "images_text_to_text", "precision": "fp32", "testcases": [{"name": "caption", "image": "x.png"}],
    }))
    return root / "families"


def test_bundle_only_resolution_keeps_a_testcase_that_is_no_request(tmp_path: Path) -> None:
    model = ManifestCatalog(_no_request_manifest(tmp_path)).resolve("example")
    with pytest.raises(BenchmarkError, match="non-empty prompt"):
        resolve_case(model, tmp_path / "model.bundle")
    case = resolve_case(model, tmp_path / "model.bundle", bundle_only=True)
    assert case.request == {} and "non-empty prompt" in case.request_error
    assert case.to_json()["request_error"] == case.request_error
    with pytest.raises(BenchmarkError, match="has no request"):
        case.with_values(runtime_root=tmp_path).worker_request()
    assert "request_error" not in resolve_case(ManifestCatalog(REPO / "families").resolve("distilgpt2"),
                                               tmp_path / "model.bundle", bundle_only=True).to_json()


def test_cli_dry_run_lists_the_bundle_of_a_testcase_that_is_no_request(tmp_path: Path, capsys) -> None:
    bundle = tmp_path / "model.bundle"
    bundle.write_bytes(b"bundle")
    assert main(["run", "--model", "example", "--manifest-root", str(_no_request_manifest(tmp_path)),
                 "--bundle", str(bundle), "--dry-run", "--no-build"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert "non-empty prompt" in payload[0]["request_error"]


def test_forecast_case_uses_public_forecast_request(tmp_path: Path) -> None:
    model = ManifestCatalog(REPO / "families").resolve("chronos-bolt-tiny-official")
    case = resolve_case(model, tmp_path / "model.bundle")
    assert case.operation == "solve"
    assert case.request["past_values"][:2] == [100.1, 100.15]


def test_data_file_accepts_named_public_task_requests(tmp_path: Path) -> None:
    image = tmp_path / "input.png"
    image.write_bytes(b"image")
    data = tmp_path / "requests.jsonl"
    data.write_text(
        "\n".join(
            (
                json.dumps({"name": "first", "request": {"prompt": "hello"}}),
                json.dumps({"name": "second", "request": {"image_path": "input.png"}}),
            )
        )
    )

    requests = _load_data_requests(data)

    assert requests[0] == ("first", {"prompt": "hello"})
    assert requests[1] == ("second", {"image_path": str(image.resolve())})


def test_data_file_rejects_duplicate_case_names(tmp_path: Path) -> None:
    data = tmp_path / "requests.json"
    data.write_text(
        json.dumps(
            [
                {"name": "same", "request": {"prompt": "one"}},
                {"name": "same", "request": {"prompt": "two"}},
            ]
        )
    )

    with pytest.raises(BenchmarkError, match="empty or repeated"):
        _load_data_requests(data)
@pytest.mark.parametrize("task", [
    "text_continuation", "conditional_text_generation", "corrupted_text_reconstruction",
    "text_summarization",
])
def test_semantic_text_benchmark_keeps_family_config_and_presence(tmp_path: Path, task: str) -> None:
    default = resolve_task_case(task, {"prompt": "Hello"}, tmp_path)
    assert default.operation == "generate"
    assert default.request == {"prompt": "Hello"}
    explicit = resolve_task_case(task, {
        "prompt": "Hello", "max_new_tokens": 0, "top_p": "wrong type", "use_chat_template": False,
        "config": {"suffix": "", "stop_ids": [0, 2], "top_p": 0.8},
    }, tmp_path)
    assert explicit.request["max_new_tokens"] == 0
    assert explicit.request["use_chat_template"] is False
    assert explicit.request["top_p"] == "wrong type"
    assert explicit.request["config"] == {"suffix": "", "stop_ids": [0, 2], "top_p": 0.8}
    # A repeated flat/nested key is preserved for native family rejection.
    special = resolve_task_case(task, {"prompt": "Hello", "inputs": {
        "generation_mode": 17, "block_length": 2.75, "threshold": "0.8",
    }}, tmp_path)
    assert special.request["generation_mode"] == 17
    assert special.request["block_length"] == 2.75
    assert special.request["threshold"] == "0.8"
    assert "text_generation_mode" not in special.request
    assert "confidence_threshold" not in special.request


def test_legacy_text_controls_keep_original_names_and_coercion(tmp_path: Path) -> None:
    value = resolve_task_case("text_generation", {"prompt": "Hello", "inputs": {
        "generation_mode": 17, "block_length": 2.75, "threshold": "0.8",
    }}, tmp_path).request
    assert value["text_generation_mode"] == "17"
    assert value["block_length"] == 2
    assert value["confidence_threshold"] == 0.8
    assert "generation_mode" not in value and "threshold" not in value


def test_translation_uses_typed_language_inputs_and_family_defaults(tmp_path: Path) -> None:
    absent = resolve_task_case("text_translation", {"inputs": {"source_text": "Bonjour"}}, tmp_path)
    assert absent.operation == "translate"
    assert absent.request == {"source_text": "Bonjour"}
    explicit = resolve_task_case("text_translation", {
        "prompt": "", "source_language": "fr", "inputs": {"target_language": "en"},
        "max_new_tokens": 0, "config": {"suffix": "", "normalize": False},
    }, tmp_path)
    assert explicit.request == {
        "source_text": "", "source_language": "fr", "target_language": "en",
        "max_new_tokens": 0, "config": {"suffix": "", "normalize": False},
    }
    assert all(source == "family manifest" for source in explicit.sources.values())


@pytest.mark.parametrize("value", [None, "", False, 3])
def test_translation_keeps_invalid_present_languages_for_native_rejection(tmp_path: Path, value) -> None:
    request = resolve_task_case("text_translation", {
        "prompt": "Bonjour", "target_language": value,
    }, tmp_path).request
    assert "target_language" in request and request["target_language"] is value
    assert "source_language" not in request


def test_translation_rejects_duplicate_languages_and_wrong_operation(tmp_path: Path) -> None:
    with pytest.raises(BenchmarkError, match="duplicate input/control for target_language"):
        resolve_task_case("text_translation", {
            "prompt": "Bonjour", "target_language": "en", "inputs": {"target_language": "de"},
        }, tmp_path)
    with pytest.raises(BenchmarkError, match="cannot run operation 'generate'"):
        resolve_task_case("text_translation", {"prompt": "Bonjour"}, tmp_path, operation="generate")


def test_translation_metrics_keep_token_rates_and_stage_timings() -> None:
    metrics = reduce_metrics("translate", [
        {"runtime_e2e_wall_ms": 20.0, "output_tokens": 4, "prefill_ms": 2.0, "decode_ms": 3.0},
    ])
    assert metrics["output_tokens_per_s"] == 200.0
    assert metrics["reported_stages_ms"]["prefill_ms"]["p50"] == 2.0
    assert metrics["reported_stages_ms"]["decode_ms"]["p50"] == 3.0


def test_engine_gpu_time_is_summarized_next_to_wall_time() -> None:
    metrics = reduce_metrics("generate", [
        {"runtime_e2e_wall_ms": 20.0, "output_tokens": 4, "engine_gpu_ms": 12.0,
         "engine_launches": 5, "engine_gpu_ms_by_label": {"prefill": 4.0, "decode": 8.0}},
        {"runtime_e2e_wall_ms": 22.0, "output_tokens": 4, "engine_gpu_ms": 14.0,
         "engine_launches": 5, "engine_gpu_ms_by_label": {"decode": 14.0}},
    ])
    assert metrics["primary"]["name"] == "runtime_e2e_wall_ms.p50"
    assert metrics["engine_gpu_ms"]["p50"] == 13.0
    assert metrics["engine_launches"]["mean"] == 5.0
    assert metrics["engine_gpu_ms_by_label"]["decode"]["min"] == 8.0
    # A call without prefill launches counts zero prefill GPU time.
    assert metrics["engine_gpu_ms_by_label"]["prefill"]["min"] == 0.0


def test_engine_gpu_time_needs_every_observation() -> None:
    metrics = reduce_metrics("generate", [
        {"runtime_e2e_wall_ms": 20.0, "output_tokens": 4, "engine_gpu_ms": 12.0},
        {"runtime_e2e_wall_ms": 22.0, "output_tokens": 4},
    ])
    assert "engine_gpu_ms" not in metrics


def test_unconditional_generation_has_no_fabricated_prompt(tmp_path: Path) -> None:
    default = resolve_task_case("unconditional_text_generation", {}, tmp_path)
    assert default.operation == "generate" and default.request == {}
    explicit = resolve_task_case("unconditional_text_generation", {
        "max_new_tokens": 0, "config": {"suffix": ""},
    }, tmp_path)
    assert explicit.request == {"max_new_tokens": 0, "config": {"suffix": ""}}
    with pytest.raises(BenchmarkError, match="has no prompt"):
        resolve_task_case("unconditional_text_generation", {"prompt": ""}, tmp_path)


@pytest.fixture
def latent_assets(tmp_path: Path) -> Path:
    for name in ("condition", "mask", "initial", "noise", "steps", "branch", "trunk"):
        (tmp_path / f"{name}.f32").write_bytes(b"\0" * 16)
    return tmp_path


def test_latent_text_requests_preserve_raw_operands_and_optional_prompt(latent_assets: Path) -> None:
    conditioned = resolve_task_case("latent_conditioned_text_generation", {"inputs": {
        "condition_latents_raw": "condition.f32", "condition_mask_path": "mask.f32",
    }}, latent_assets)
    assert conditioned.operation == "generate"
    assert conditioned.request == {
        "condition_latents_path": str(latent_assets / "condition.f32"),
        "condition_mask_path": str(latent_assets / "mask.f32"),
    }
    replay = resolve_task_case("latent_replay_to_text", {
        "prompt": "", "inputs": {"sde_noise_raw": "noise.f32", "sampling_steps_raw": "steps.f32"},
        "config": {"sampling_steps": [0.0, 0.5, 1.0]},
    }, latent_assets)
    assert replay.request == {
        "sde_noises_path": str(latent_assets / "noise.f32"),
        "sampling_steps_path": str(latent_assets / "steps.f32"), "prompt": "",
        "config": {"sampling_steps": [0.0, 0.5, 1.0]},
    }  # A duplicate schedule remains explicit for native rejection.


def test_latent_replay_rejects_missing_or_wrong_kind_of_operands(latent_assets: Path) -> None:
    with pytest.raises(BenchmarkError, match="requires initial latents or SDE noise"):
        resolve_task_case("latent_replay_to_text", {"prompt": "text"}, latent_assets)
    with pytest.raises(BenchmarkError, match="requires condition latents and mask"):
        resolve_task_case("latent_conditioned_text_generation", {
            "condition_latents_path": "condition.f32",
        }, latent_assets)
    with pytest.raises(BenchmarkError, match="require the conditioned latent Task"):
        resolve_task_case("latent_replay_to_text", {
            "condition_latents_path": "condition.f32", "initial_latents_path": "initial.f32",
        }, latent_assets)


@pytest.mark.parametrize("task,operation,count_field,metric", [
    ("latent_denoising_step", "denoise", "latent_elements", "latent_elements_per_s"),
    ("latent_to_token_logits", "decode_logits", "logit_elements", "logit_elements_per_s"),
])
def test_latent_steps_preserve_logical_or_native_packed_inputs_without_token_inference(
    latent_assets: Path, task: str, operation: str, count_field: str, metric: str
) -> None:
    logical = resolve_task_case(task, {"inputs": {
        "latents_path": "condition.f32", "shape": [2, 2], "timestep": 0.0,
        "self_condition_path": "initial.f32",
    }}, latent_assets)
    assert logical.operation == operation
    assert logical.request == {
        "latents_path": str(latent_assets / "condition.f32"), "shape": [2, 2], "timestep": 0.0,
        "self_condition_path": str(latent_assets / "initial.f32"),
    }
    packed = resolve_task_case(task, {
        "inputs": {"branch": "branch.f32", "trunk": "trunk.f32"},
        "config": {"self_cond_cfg_scale": 0.0},
    }, latent_assets)
    assert packed.request == {
        "branch_path": str(latent_assets / "branch.f32"),
        "trunk_path": str(latent_assets / "trunk.f32"), "config": {"self_cond_cfg_scale": 0.0},
    }
    metrics = reduce_metrics(operation, [{"runtime_e2e_wall_ms": 20.0, count_field: 6}])
    assert metrics[metric] == 300.0 and metrics["request_throughput_per_s"] == 50.0
    assert "output_tokens_per_s" not in metrics
    with pytest.raises(BenchmarkError, match="cannot be combined"):
        resolve_task_case(task, {"inputs": {
            "branch": "branch.f32", "trunk": "trunk.f32", "self_condition_path": "initial.f32",
        }}, latent_assets)


@pytest.mark.parametrize("task", [
    "series_to_point_forecast", "series_to_quantile_forecast", "series_to_point_and_quantile_forecast",
])
def test_semantic_forecast_does_not_override_family_frequency(tmp_path: Path, task: str) -> None:
    resolved = resolve_task_case(task, {"inputs": {"past_values": [1, 2, 3]}}, tmp_path)
    assert resolved.operation == "solve"
    assert resolved.request == {"past_values": [1.0, 2.0, 3.0]}
    explicit = resolve_task_case(task, {"inputs": {"past_values": [1, 2], "frequency": 0}}, tmp_path)
    assert explicit.request["frequency"] == 0


@pytest.mark.parametrize("task,operation", [
    ("text_to_audio", "generate_audio"), ("text_to_speech", "generate_audio"),
    ("streaming_text_to_speech", "generate_audio"), ("speech_to_speech_response", "speak"),
    ("speech_transcription", "transcribe"), ("speech_translation", "transcribe"),
    ("streaming_speech_transcription", "transcribe"),
])
def test_semantic_audio_preserves_types_and_family_defaults(
    tmp_path: Path, task: str, operation: str
) -> None:
    (tmp_path / "input.wav").write_bytes(b"fixture")
    base = {"prompt": "Hello", "inputs": {"audio": "input.wav"}}
    resolved = resolve_task_case(task, base, tmp_path)
    assert resolved.operation == operation
    assert resolved.request == (
        {"prompt": "Hello"} if operation == "generate_audio"
        else {"audio_path": str(tmp_path / "input.wav")}
    )
    explicit = resolve_task_case(task, {
        **base, "max_new_tokens": 0, "seed": 2**40, "speaker": 3, "language": "",
        "streaming": "false", "chunk_ms": 0.75, "target_language": None,
        "config": {"normalize": False, "suffix": "", "sampling_steps": [0.0, 0.5]},
    }, tmp_path)
    assert explicit.request["max_new_tokens"] == 0
    assert explicit.request["seed"] == 2**40
    assert explicit.request["speaker"] == 3
    assert explicit.request["language"] == ""
    assert explicit.request["streaming"] == "false"
    assert explicit.request["chunk_ms"] == 0.75
    assert explicit.request["target_language"] is None
    assert explicit.request["config"] == {
        "normalize": False, "suffix": "", "sampling_steps": [0.0, 0.5],
    }


def test_semantic_speech_limit_alias_preserves_value_and_rejects_duplicate(tmp_path: Path) -> None:
    (tmp_path / "input.wav").write_bytes(b"fixture")
    case = {"inputs": {"audio": "input.wav", "tail_frames": 0}, "speech_test_max_frames": 2.5}
    result = resolve_task_case("speech_to_speech_response", case, tmp_path)
    assert result.request["max_new_tokens"] == 2.5
    assert result.request["tail_frames"] == 0
    with pytest.raises(BenchmarkError, match="duplicate limits"):
        resolve_task_case("speech_to_speech_response", {**case, "max_new_tokens": 5}, tmp_path)


def test_semantic_speech_response_preserves_listen_tail_without_legacy_seed(tmp_path: Path) -> None:
    (tmp_path / "input.wav").write_bytes(b"fixture")
    result = resolve_task_case(
        "speech_to_speech_response",
        {"inputs": {"audio": "input.wav"}, "max_new_tokens": 300, "tail_frames": 125},
        tmp_path,
    )
    assert result.request == {
        "audio_path": str(tmp_path / "input.wav"),
        "max_new_tokens": 300,
        "tail_frames": 125,
    }


def test_semantic_vlm_benchmark_keeps_image_and_rejects_bad_config(tmp_path: Path) -> None:
    image = tmp_path / "image.ppm"
    image.write_bytes(b"P6\n1 1\n255\nabc")
    case = resolve_task_case("images_text_to_text", {"prompt": "Describe", "image": str(image)}, tmp_path)
    assert case.request == {"prompt": "Describe", "image_path": str(image)}
    with pytest.raises(BenchmarkError, match="config must be an object"):
        resolve_task_case("text_continuation", {"prompt": "Hello", "config": []}, tmp_path)
    with pytest.raises(BenchmarkError, match="requires a semantic Task"):
        resolve_task_case("text_generation", {"prompt": "Hello", "config": {}}, tmp_path)


@pytest.fixture
def sdk_assets(tmp_path: Path) -> Path:
    for name in ("image.ppm", "second.ppm"):
        (tmp_path / name).write_bytes(b"P6\n1 1\n255\nabc")
    for name in ("state.f32", "latents.f32"):
        (tmp_path / name).write_bytes(b"\0" * 16)
    return tmp_path


def test_metric_geometry_has_an_image_input_and_preserves_optional_config(sdk_assets: Path) -> None:
    default = resolve_task_case("image_to_metric_geometry", {"image": "image.ppm"}, sdk_assets)
    assert default.operation == "geometry"
    assert default.request == {"image_path": str(sdk_assets / "image.ppm")}
    explicit = resolve_task_case("image_to_metric_geometry", {
        "inputs": {"image_path": "image.ppm", "fov_x": 0.0}, "config": {"resolution_level": 0},
    }, sdk_assets)
    assert explicit.request == {
        "image_path": str(sdk_assets / "image.ppm"), "fov_x": 0.0, "config": {"resolution_level": 0},
    }


def test_legacy_monocular_geometry_uses_the_same_public_request(sdk_assets: Path) -> None:
    result = resolve_task_case("monocular_geometry", {"image": "image.ppm"}, sdk_assets)

    assert result.operation == "geometry"
    assert result.request == {"image_path": str(sdk_assets / "image.ppm")}


def test_image_only_detection_has_no_text_or_postprocessing_defaults(sdk_assets: Path) -> None:
    result = resolve_task_case("image_to_boxes", {"image": "image.ppm", "config": {"score": 0.0}}, sdk_assets)
    assert result.operation == "detect"
    assert result.request == {"image_path": str(sdk_assets / "image.ppm"), "config": {"score": 0.0}}
    with pytest.raises(BenchmarkError, match="has no prompt"):
        resolve_task_case("image_to_boxes", {"image": "image.ppm", "prompt": ""}, sdk_assets)
    metrics = reduce_metrics("detect", [{"runtime_e2e_wall_ms": 20.0, "detected_images": 1, "detections": 0}])
    assert metrics["images_per_s"] == 50.0 and metrics["detections_per_s"] == 0.0


def test_legacy_image_task_accepts_canonical_image_path(sdk_assets: Path) -> None:
    result = resolve_task_case("object_detection", {"image_path": "image.ppm"}, sdk_assets)

    assert result.request == {
        "image_path": str(sdk_assets / "image.ppm"),
        "batch_size": 1,
    }


def test_legacy_reranking_accepts_canonical_query_and_documents(sdk_assets: Path) -> None:
    result = resolve_task_case(
        "reranking",
        {"query": "question", "documents": ["second", "first"]},
        sdk_assets,
    )

    assert result.request == {
        "query": "question",
        "documents": ["second", "first"],
    }


def test_structure_input_keeps_document_bytes_and_source_path_opaque(tmp_path: Path) -> None:
    document = tmp_path / "prepared.bytes"
    document.write_bytes(b"B2RQ\0\x7f")
    source_path = "relative/source\0name.yaml"
    result = resolve_task_case("molecular_document_to_structure", {
        "inputs": {"input_path": document.name, "input_encoding": "b2rq", "source_path": source_path},
        "config": {"seed": 0, "include_confidence": False, "sampling_steps": 1},
    }, tmp_path)
    assert result.operation == "predict_structure"
    assert result.request == {
        "document_path": str(document), "input_encoding": "b2rq", "source_path": source_path,
        "config": {"seed": 0, "include_confidence": False, "sampling_steps": 1},
    }
    model = ManifestCatalog(REPO / "families").resolve("distilgpt2")
    case = resolve_case(model, tmp_path / "model.bundle").with_values(
        request=result.request, runtime_root=tmp_path,
    )
    assert case.worker_request()["request"]["source_path"] == source_path
    assert document.read_bytes() == b"B2RQ\0\x7f"


@pytest.mark.parametrize("extension,encoding", [("yaml", "yaml"), ("yml", "yaml"), ("json", "json"), ("b2rq", "b2rq")])
def test_structure_encoding_defaults_follow_the_cli_without_config_defaults(tmp_path: Path, extension: str, encoding: str) -> None:
    document = tmp_path / f"input.{extension}"
    document.write_bytes(b"opaque")
    result = resolve_task_case("molecular_document_to_structure", {"document_path": document.name}, tmp_path)
    assert result.request == {"document_path": str(document), "input_encoding": encoding, "source_path": str(document)}
    assert result.sources["input_encoding"] == result.sources["source_path"] == "task default"
    assert "seed" not in result.request and "sampling_steps" not in result.request
    explicit = resolve_task_case("molecular_document_to_structure", {
        "document_path": document.name, "input_encoding": "", "source_path": "", "num_steps": 0,
        "config": {"sampling_steps": 1},
    }, tmp_path)
    assert explicit.request["input_encoding"] == explicit.request["source_path"] == ""
    assert explicit.request["sampling_steps"] == 0
    assert explicit.request["config"] == {"sampling_steps": 1}


def test_unknown_structure_extension_requires_explicit_encoding(tmp_path: Path) -> None:
    (tmp_path / "request.bytes").write_bytes(b"opaque")
    with pytest.raises(BenchmarkError, match="specify input_encoding"):
        resolve_task_case("molecular_document_to_structure", {"document_path": "request.bytes"}, tmp_path)
    metrics = reduce_metrics("predict_structure", [{"runtime_e2e_wall_ms": 50.0, "structures": 1}])
    assert metrics["structures_per_s"] == 20.0
    assert "output_tokens_per_s" not in metrics


def test_regression_values_preserve_target_semantics(tmp_path: Path) -> None:
    supplied = {"inputs": {"past_values": [1, 2, 3, 4], "shape": [2, 2],
                           "observed_mask": [1, 0, 1, 1]}, "config": {"scale": 0.0}}
    resolved = resolve_task_case("series_to_regression_values", supplied, tmp_path)
    assert resolved.operation == "regress"
    assert resolved.request == {**supplied["inputs"], "config": {"scale": 0.0}}
    assert "horizon_steps" not in resolved.request and "distribution" not in resolved.request
    with pytest.raises(BenchmarkError, match="no distribution"):
        resolve_task_case("series_to_regression_values",
                          {**supplied, "distribution": "normal"}, tmp_path)
    metrics = reduce_metrics("regress", [
        {"runtime_e2e_wall_ms": 20.0, "regression_targets": 2, "parameter_elements": 0}])
    assert metrics["targets_per_s"] == 100.0
    assert metrics["parameter_elements_per_s"] == 0.0


def test_regression_distribution_preserves_masked_history_and_target_semantics(tmp_path: Path) -> None:
    supplied = {"inputs": {"past_values": [1.0, None, 3.0, 4.0], "shape": [2, 2],
                            "observed_mask": [1, 0, 1, 1]},
                "config": {"distribution": "student_t"}}
    resolved = resolve_task_case("series_to_regression_distribution", supplied, tmp_path)
    assert resolved.operation == "regress"
    assert resolved.request == {
        "past_values": [1.0, None, 3.0, 4.0], "shape": [2, 2], "observed_mask": [1, 0, 1, 1],
        "config": {"distribution": "student_t"},
    }
    assert "frequency" not in resolved.request
    supplied["inputs"]["past_values"][0] = 9.0
    assert resolved.request["past_values"][0] == 1.0
    metrics = reduce_metrics("regress", [
        {"runtime_e2e_wall_ms": 20.0, "regression_targets": 2, "parameter_elements": 6},
    ])
    assert metrics["targets_per_s"] == 100.0
    assert metrics["parameter_elements_per_s"] == 300.0
    assert "forecast_elements_per_s" not in metrics


@pytest.mark.parametrize("task", [
    "batch_speech_transcription", "batch_speech_translation", "mixed_batch_speech_to_text",
])
def test_native_speech_batch_preserves_each_item_and_has_no_global_defaults(tmp_path: Path, task: str) -> None:
    (tmp_path / "a.wav").write_bytes(b"fixture")
    (tmp_path / "b.wav").write_bytes(b"fixture")
    items = [{"audio": "a.wav", "config": {"suffix": ""}},
             {"audio_path": "b.wav", "source_language": "fr", "config": {"suffix": "?"}}]
    if task == "batch_speech_translation":
        items[1]["target_language"] = "de"
    if task == "mixed_batch_speech_to_text":
        items[0]["kind"] = "transcription"
        items[1].update(kind="translation", target_language="de")
    resolved = resolve_task_case(task, {"inputs": {"items": items}}, tmp_path)
    assert resolved.operation == "transcribe"
    assert set(resolved.request) == {"items"}
    assert [item["audio_path"] for item in resolved.request["items"]] == [
        str(tmp_path / "a.wav"), str(tmp_path / "b.wav"),
    ]
    assert "source_language" not in resolved.request["items"][0]
    assert "target_language" not in resolved.request["items"][0]
    assert resolved.request["items"][1]["source_language"] == "fr"
    items[0]["config"]["suffix"] = "changed"
    assert resolved.request["items"][0]["config"] == {"suffix": ""}
    with pytest.raises(BenchmarkError, match="belongs to each"):
        resolve_task_case(task, {"inputs": {"items": items}, "config": {}}, tmp_path)
    with pytest.raises(BenchmarkError, match="belongs to each"):
        resolve_task_case(task, {"inputs": {"items": items}, "source_language": "en"}, tmp_path)


@pytest.mark.parametrize("items", [None, [], [None], "audio.wav"])
def test_native_speech_batch_requires_a_nonempty_array_of_items(tmp_path: Path, items) -> None:
    with pytest.raises(BenchmarkError, match="batch speech"):
        resolve_task_case("batch_speech_transcription", {"inputs": {"items": items}}, tmp_path)


def test_action_queue_preserves_order_and_separates_create_from_step_config(sdk_assets: Path) -> None:
    observations = [
        {"image": "image.ppm", "state": "state.f32", "config": {}},
        {"image_path": "second.ppm", "state_path": "state.f32", "config": {"tag": "step"}},
    ]
    resolved = resolve_task_case("image_state_action_queue", {
        "inputs": {"observations": observations}, "config": {"tag": "session"},
    }, sdk_assets)
    assert resolved.operation == "control_queue"
    assert resolved.request["config"] == {"tag": "session"}
    assert [step["image_path"] for step in resolved.request["observations"]] == [
        str(sdk_assets / "image.ppm"), str(sdk_assets / "second.ppm"),
    ]
    assert [step["config"] for step in resolved.request["observations"]] == [{}, {"tag": "step"}]
    observations[1]["config"]["tag"] = "changed"
    assert resolved.request["observations"][1]["config"] == {"tag": "step"}
    with pytest.raises(BenchmarkError, match="nonempty observations"):
        resolve_task_case("image_state_action_queue", {"observations": []}, sdk_assets)
    with pytest.raises(BenchmarkError, match="state_path"):
        resolve_task_case("image_state_action_queue", {"observations": [{"image": "image.ppm"}]}, sdk_assets)


@pytest.mark.parametrize("task", ["duplex_speech_dialogue", "offline_speech_dialogue"])
def test_speech_dialogue_has_explicit_audio_and_keeps_prompt_presence(tmp_path: Path, task: str) -> None:
    (tmp_path / "input.wav").write_bytes(b"fixture")
    default = resolve_task_case(task, {"audio": "input.wav"}, tmp_path)
    assert default.operation == "speech_dialogue"
    assert default.request == {"audio_path": str(tmp_path / "input.wav")}
    explicit = resolve_task_case(task, {
        "inputs": {"audio_path": "input.wav", "system_prompt": "", "chunk_frames": 1, "timeout_ms": 0},
        "config": {"bool": False},
    }, tmp_path)
    assert explicit.request == {"audio_path": str(tmp_path / "input.wav"), "system_prompt": "",
                                "chunk_frames": 1, "timeout_ms": 0, "config": {"bool": False}}
    with pytest.raises(BenchmarkError, match="require tool_speech_dialogue"):
        resolve_task_case(task, {"audio": "input.wav", "tool_replies": []}, tmp_path)


def test_tool_speech_dialogue_keeps_preset_replies_and_acknowledgement_lists(tmp_path: Path) -> None:
    (tmp_path / "input.wav").write_bytes(b"fixture")
    tools = [{"name": "lookup", "description": "", "parameters_schema_json": '{ "type": "object" }'}]
    replies = [{"name": "lookup", "content_text": "preset\0error", "is_error": True}]
    resolved = resolve_task_case("tool_speech_dialogue", {
        "audio": "input.wav", "tools": tools, "tool_replies": replies,
        "acknowledgements": [{"tool_name": "lookup", "messages": ["first", "second"]}],
        "default_acknowledgements": [],
    }, tmp_path)
    assert resolved.request["tools"] == tools and resolved.request["tool_replies"] == replies
    assert resolved.request["acknowledgements"][0]["messages"] == ["first", "second"]
    assert resolved.request["default_acknowledgements"] == []
    replies[0]["content_text"] = "changed"
    assert resolved.request["tool_replies"][0]["content_text"] == "preset\0error"
    with pytest.raises(BenchmarkError, match="explicit tool_replies"):
        resolve_task_case("tool_speech_dialogue", {"audio": "input.wav", "tools": tools}, tmp_path)
    with pytest.raises(BenchmarkError, match="audio_path"):
        resolve_task_case("tool_speech_dialogue", {"tools": tools, "tool_replies": replies}, tmp_path)


def test_session_metrics_use_complete_lifecycle_duration_without_text_token_guesses() -> None:
    control = reduce_metrics("control_queue", [{"runtime_e2e_wall_ms": 10.0, "action_steps": 3}])
    assert control["action_steps_per_s"] == 300.0
    speech = reduce_metrics("speech_dialogue", [
        {"runtime_e2e_wall_ms": 50.0, "input_audio_seconds": 0.1, "output_audio_seconds": 0.04},
    ])
    assert speech["input_audio_seconds_per_s"] == 2.0
    assert speech["audio_seconds_per_s"] == 0.04 / 0.05
    assert "output_tokens_per_s" not in speech


@pytest.mark.parametrize("task", ["frames_to_detected_mask_tracks", "frames_text_to_mask_tracks", "prompt_frame_text_to_mask_tracks"])
def test_tracking_inputs_preserve_clip_order_and_distinct_prompt_roles(sdk_assets: Path, task: str) -> None:
    case = {"frame_paths": ["second.ppm", "image.ppm"], "timestamps_seconds": [0.0, 0.75]}
    if task != "frames_to_detected_mask_tracks":
        case["prompt"] = "bird"
    result = resolve_task_case(task, case, sdk_assets)
    assert result.operation == "track_masks"
    assert result.request["frame_paths"] == [str(sdk_assets / "second.ppm"), str(sdk_assets / "image.ppm")]
    assert result.request["timestamps_seconds"] == [0.0, 0.75]
    assert ("prompt" in result.request) == (task != "frames_to_detected_mask_tracks")
    if task == "frames_to_detected_mask_tracks":
        case["device_masks"] = True
        assert resolve_task_case(task, case, sdk_assets).request["device_masks"] is True
        case["prompt"] = ""
        with pytest.raises(BenchmarkError, match="no text prompt"):
            resolve_task_case(task, case, sdk_assets)
    elif task == "prompt_frame_text_to_mask_tracks":
        case["segment_config"] = {}
        with pytest.raises(BenchmarkError, match="creation only"):
            resolve_task_case(task, case, sdk_assets)


def test_pose_replay_requires_explicit_crop_query_and_input_geometry(latent_assets: Path) -> None:
    batch = {"stage": "refinement", "iteration": 0, "shape": [2, 1, 1, 6],
             "query_poses_path": "condition.f32", "rendered_path": "initial.f32", "observed_path": "mask.f32"}
    initial = {"candidate_poses_path": "condition.f32", "hypothesis_count": 2, "mesh_diameter_meters": 0.0,
               "crop_batches": [batch], "config": {"refinement_iterations": 1}}
    result = resolve_task_case("pose_hypotheses_crops_to_refined_poses", initial, latent_assets)
    assert result.operation == "refine_pose"
    assert result.request["mesh_diameter_meters"] == 0.0  # Native contract rejects it; no guessed diameter.
    assert result.request["crop_batches"][0]["query_poses_path"] == str(latent_assets / "condition.f32")
    assert result.request["crop_batches"][0]["shape"] == [2, 1, 1, 6]
    tracked = resolve_task_case("crop_pose_tracking", {
        "initialization": initial, "updates": [{"crop_batches": [batch], "config": {}}], "config": {},
    }, latent_assets)
    assert tracked.operation == "track_pose"
    assert tracked.request["updates"][0]["config"] == {}
    assert tracked.request["initialization"]["config"] == {"refinement_iterations": 1}
    for invalid in (1, "true"):
        batch["pose_independent"] = invalid
        with pytest.raises(BenchmarkError, match="pose_independent must be a boolean"):
            resolve_task_case("pose_hypotheses_crops_to_refined_poses", initial, latent_assets)
    batch["pose_independent"] = False
    explicit = resolve_task_case("pose_hypotheses_crops_to_refined_poses", initial, latent_assets)
    assert explicit.request["crop_batches"][0]["query_poses_path"] == str(latent_assets / "condition.f32")
    del batch["query_poses_path"]
    with pytest.raises(BenchmarkError, match="query_poses_path"):
        resolve_task_case("pose_hypotheses_crops_to_refined_poses", initial, latent_assets)
    del batch["pose_independent"]
    with pytest.raises(BenchmarkError, match="query_poses_path"):
        resolve_task_case("pose_hypotheses_crops_to_refined_poses", initial, latent_assets)
    for invalid in (1, "true"):
        batch["pose_independent"] = invalid
        with pytest.raises(BenchmarkError, match="pose_independent must be a boolean"):
            resolve_task_case("pose_hypotheses_crops_to_refined_poses", initial, latent_assets)
    batch["pose_independent"] = True
    for task, case in (
        ("pose_hypotheses_crops_to_refined_poses", initial),
        ("crop_pose_tracking", {"initialization": initial, "updates": [{"crop_batches": [batch]}]}),
    ):
        fixed = resolve_task_case(task, case, latent_assets).request
        entry = (fixed["updates"][0] if "updates" in fixed else fixed)["crop_batches"][0]
        assert entry["pose_independent"] is True and "query_poses_path" not in entry
    batch["query_poses_path"] = "condition.f32"
    with pytest.raises(BenchmarkError, match="query_poses_path"):
        resolve_task_case("pose_hypotheses_crops_to_refined_poses", initial, latent_assets)


@pytest.mark.parametrize("task,operation", [
    ("pose_hypotheses_crops_to_refined_poses", "refine_pose"), ("crop_pose_tracking", "track_pose"),
])
def test_external_pose_records_complete_a_testcase_without_rendered_assets(
    task: str, operation: str, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    root = tmp_path / "catalog"
    manifest = root / "example/tests/manifests/pose.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({
        "name": "pose", "family": "example", "task": task, "bundle": "pose.bundle",
        "precision": "fp32", "testcases": [{"name": "external-crops"}],
    }))
    bundle = tmp_path / "pose.bundle"
    bundle.touch()
    args = ["run", "--model", "pose", "--manifest-root", str(root), "--bundle", str(bundle),
            "--no-build", "--dry-run"]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)[0]["request_error"]
    asset = tmp_path / "crop.f32"
    asset.touch()
    batch = {"stage": "refinement", "iteration": 0, "shape": [1, 1, 1, 6], "pose_independent": True,
             "rendered_path": asset.name, "observed_path": asset.name}
    records = []
    for name in ("first", "second"):
        poses = tmp_path / f"{name}.f32"
        poses.touch()
        initial = {"candidate_poses_path": poses.name, "hypothesis_count": 1, "mesh_diameter_meters": 1.0,
                   "crop_batches": [batch]}
        initial.update(refinement_iterations=1, score_hypotheses=False)
        request = ({"initialization": initial, "updates": [{"crop_batches": [batch]}]}
                   if operation == "track_pose" else initial)
        records.append({"name": name, "request": request})
    data = tmp_path / "requests.json"
    data.write_text(json.dumps(records))
    assert main([*args, "--data", str(data), "--sweep", "measurement.warmup=0,2"]) == 0
    cases = json.loads(capsys.readouterr().out)
    assert [c["name"].split("/")[-1] for c in cases] == ["first", "second"] * 2
    assert [c["measurement"]["warmup"] for c in cases] == [0, 0, 2, 2]
    for case in cases:
        assert case["operation"] == operation and case["measurement"]["iterations"] == 5
        assert "request_error" not in case and case["testcase"] == "external-crops"
        payload = case["request"].get("initialization", case["request"])
        assert payload["candidate_poses_path"] == str(tmp_path / (case["name"].split("/")[-1] + ".f32"))
        assert payload["crop_batches"][0]["rendered_path"] == str(asset)
        assert payload["refinement_iterations"] == 1
        assert payload["score_hypotheses"] is False

    data.write_text(json.dumps([records[0], {"name": "incomplete", "request": {}}]))
    with pytest.raises(SystemExit):
        main([*args, "--data", str(data)])
    assert "requires" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main([*args, "--data", str(data), "--operation", "generate"])
    assert "cannot run operation" in capsys.readouterr().err

    if operation == "refine_pose":
        available = json.loads(manifest.read_text())
        complete = dict(records[0]["request"])
        complete["candidate_poses_path"] = str(tmp_path / "first.f32")
        complete["crop_batches"] = [{**batch, "rendered_path": str(asset), "observed_path": str(asset)}]
        available["testcases"][0]["inputs"] = complete
        manifest.write_text(json.dumps(available))
        assert main(args) == 0
        original = json.loads(capsys.readouterr().out)[0]
        data.write_text(json.dumps({"mesh_diameter_meters": 2.0}))
        assert main([*args, "--data", str(data)]) == 0
        merged = json.loads(capsys.readouterr().out)[0]
        assert merged["request"] == {**original["request"], "mesh_diameter_meters": 2.0}
        assert original["measurement"] == merged["measurement"]



@pytest.mark.parametrize("task,initial_inputs,field,values", [
    ("structured_decision", {"max_state_tokens": 9}, "document", ['{"x":1}', '{"x":2}']),
    ("series_to_point_forecast", {"frequency": 1}, "past_values", [[1, 2], [3, 4]]),
    ("batch_series_to_point_forecast", {}, "items", [[{"past_values": [1, 2]}], [{"past_values": [3]}]]),
])
def test_external_records_supply_nested_task_inputs(task, initial_inputs, field, values, tmp_path, capsys):
    root = tmp_path / "catalog"
    manifest = root / "example/tests/manifests/external.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({
        "name": "external", "family": "example", "task": task, "bundle": "model.bundle",
        "precision": "fp32", "testcases": [{"name": "no-payload", "inputs": initial_inputs}],
    }))
    bundle = tmp_path / "model.bundle"
    bundle.touch()
    data = tmp_path / "records.json"
    records = []
    for index, value in enumerate(values):
        request = {field: value}
        if task == "structured_decision" and index:
            request["max_state_tokens"] = 12
        if task == "series_to_point_forecast" and index:
            request["config"] = {"prediction_length": 2}
        records.append({"name": f"example-{index}", "request": request})
    data.write_text(json.dumps(records))
    args = ["run", "--model", "external", "--manifest-root", str(root), "--bundle", str(bundle),
            "--data", str(data), "--no-build", "--dry-run"]
    assert main(args) == 0
    cases = json.loads(capsys.readouterr().out)
    assert [c["request"][field] for c in cases] == values
    assert all("request_error" not in c for c in cases)
    if task == "structured_decision":
        assert [c["request"]["max_state_tokens"] for c in cases] == [9, 12]
    if task == "series_to_point_forecast":
        assert cases[1]["request"]["config"] == {"prediction_length": 2}
        assert all(c["request"]["frequency"] == 1 for c in cases)
    data.write_text(json.dumps([records[0], {"name": "absent", "request": {}}]))
    with pytest.raises(SystemExit):
        main(args)
    assert "requires" in capsys.readouterr().err


@pytest.mark.parametrize("task, asset_key", [
    ("text_prediction_positions_to_token_scores", None),
    ("images_text_to_text", "image_path"),
    ("audio_text_to_text", "audio_path"),
])
def test_external_token_and_media_payloads_use_real_task_adapters(task, asset_key, tmp_path, capsys):
    root = tmp_path / "catalog"
    manifest = root / "example/tests/manifests/external.json"
    manifest.parent.mkdir(parents=True)
    testcase = {"name": "from-data"}
    if asset_key:
        testcase["prompt"] = "Describe the input."
    record = {"name": "external", "family": "example", "task": task, "bundle": "model.bundle",
              "precision": "fp32", "testcases": [testcase]}
    manifest.write_text(json.dumps(record))
    bundle = tmp_path / "model.bundle"
    bundle.touch()
    records = []
    for index in (0, 1):
        if asset_key:
            asset = tmp_path / f"asset-{index}"
            asset.write_bytes(b"fixture")
            request = {asset_key: str(asset)}
        else:
            request = {"token_ids": [10 + index, 20], "attention_mask": [1, 1],
                       "segment_ids": [0, 0], "prediction_positions": [index]}
            if index:
                request["blocked_attention"] = [1, 0]
        records.append({"name": str(index), "request": request})
    data = tmp_path / "records.json"
    data.write_text(json.dumps(records))
    args = ["run", "--model", "external", "--manifest-root", str(root), "--bundle", str(bundle),
            "--data", str(data), "--no-build", "--dry-run"]
    assert main(args) == 0
    resolved = json.loads(capsys.readouterr().out)
    assert len(resolved) == len(records)
    for example, case in zip(records, resolved):
        for key, value in example["request"].items():
            assert case["request"][key] == value
    # Existing outer-level manifest fields still work without a data file.
    testcase.update(records[-1]["request"])
    manifest.write_text(json.dumps(record))
    assert main([x for x in args if x not in ("--data", str(data))]) == 0
    direct = json.loads(capsys.readouterr().out)[0]["request"]
    assert all(direct[k] == value for k, value in records[-1]["request"].items())


@pytest.mark.parametrize("task,original,canonical", [
    ("images_text_to_text", "test_image", "image_path"),
    ("audio_text_to_text", "test_input_audio", "audio_path"),
])
def test_external_canonical_media_replaces_legacy_template_asset(task, original, canonical, tmp_path, capsys):
    root = tmp_path / "catalog"
    manifest = root / "example/tests/manifests/external.json"
    manifest.parent.mkdir(parents=True)
    bundle = tmp_path / "model.bundle"
    bundle.touch()
    available = tmp_path / "present"
    available.touch()
    missing = tmp_path / "absent"
    data = tmp_path / "records.json"
    args = ["run", "--model", "external", "--manifest-root", str(root), "--bundle", str(bundle),
            "--data", str(data), "--no-build", "--dry-run"]

    def stage(template, external):
        manifest.write_text(json.dumps({
            "name": "external", "family": "example", "task": task, "bundle": "model.bundle",
            "precision": "fp32", "testcases": [{"name": "media", "prompt": "Describe.", original: str(template)}],
        }))
        data.write_text(json.dumps([{"request": {canonical: str(external)}}]))

    stage(missing, available)
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)[0]["request"][canonical] == str(available)
    stage(available, missing)
    with pytest.raises(SystemExit):
        main(args)
    message = capsys.readouterr().err
    assert "requires an audio input" in message or f"asset does not exist: {missing}" in message


def test_external_language_controls_override_legacy_adapter_defaults(tmp_path, capsys):
    root = tmp_path / "catalog"
    manifest = root / "example/tests/manifests/external.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"name": "external", "family": "example", "task": "text_generation",
                                    "bundle": "model.bundle", "precision": "fp32",
                                    "testcases": [{"name": "generate", "prompt": "Hello."}]}))
    bundle = tmp_path / "model.bundle"
    bundle.touch()
    data = tmp_path / "data.json"
    controls = {"max_new_tokens": 3, "top_k": 4, "seed": 17, "top_p": 0.91}
    data.write_text(json.dumps([{"request": controls}]))
    assert main(["run", "--model", "external", "--manifest-root", str(root), "--bundle", str(bundle),
                 "--data", str(data), "--no-build", "--dry-run", "--sweep", "measurement.warmup=0,2"]) == 0
    cases = json.loads(capsys.readouterr().out)
    assert [c["measurement"]["warmup"] for c in cases] == [0, 2]
    assert all(c["request"][k] == value for c in cases for k, value in controls.items())


@pytest.mark.parametrize("bad", [None, 4, "12", [True], [1.25]])
def test_masked_token_records_require_integer_arrays(bad, tmp_path):
    request = {"token_ids": [1, 2], "attention_mask": [1, 1], "segment_ids": [0, 0],
               "prediction_positions": [0], "blocked_attention": [0, 1]}
    for field in request:
        with pytest.raises(BenchmarkError, match=field):
            resolve_task_case("text_prediction_positions_to_token_scores",
                              {"name": "malformed", "inputs": {**request, field: bad}}, tmp_path)


@pytest.mark.parametrize("task,template,record,expected", [
    ("image_generation", {"test_prompt": "old"}, {"prompt": "new"}, {"prompt": "new"}),
    ("text_to_image", {"prompt": "old"}, {"test_prompt": "new"}, {"prompt": "new"}),
    ("monocular_depth", {"test_image": "missing"}, {"image_path": "@new"}, {"image_path": "@new"}),
    ("image_to_boxes", {"test_image": "missing"}, {"image": "@new"}, {"image_path": "@new"}),
    ("structured_decision", {"inputs": {"document_path": "missing"}}, {"document": "{}"}, {"document": "{}"}),
    ("structured_decision", {"inputs": {"document": "old"}}, {"document_path": "@doc"}, {"document": "{}"}),
    ("text_to_head_scores", {"prompt_file": "missing"}, {"token_ids": [1, 2]}, {"token_ids": [1, 2]}),
    ("text_to_head_scores", {"inputs": {"token_ids": [1, 2]}}, {"prompt": "new"}, {"prompt": "new"}),
    ("stereo_images_to_disparity", {"inputs": {"left_image": "missing", "right_image": "@other"}},
     {"left_image_path": "@new"}, {"left_image_path": "@new", "right_image_path": "@other"}),
    ("image_trimap_to_alpha", {"test_image": "missing", "inputs": {"trimap": "@other"}},
     {"image_path": "@new"}, {"image_path": "@new", "trimap_path": "@other"}),
    ("text_to_head_scores", {"prompt": "old"}, {"prompt": "new", "token_ids": [1]}, None),
    ("monocular_depth", {"test_image": "@other"}, {"image_path": "@new", "image": "@other"}, None),
    ("structured_decision", {"inputs": {"document": "old"}}, {"document": "{}", "document_path": "@doc"}, None),
    ("text_to_image", {"prompt": "old"}, {"prompt": "new", "test_prompt": "also new"}, None),
])
def test_external_record_selects_each_input_independently(task, template, record, expected, tmp_path, capsys):
    files = {}
    for name in ("new", "other", "doc"):
        path = tmp_path / name
        path.write_text("{}" if name == "doc" else "asset")
        files["@" + name] = str(path)

    def assets(obj):
        if isinstance(obj, dict):
            return {k: assets(v) for k, v in obj.items()}
        return files.get(obj, obj) if isinstance(obj, str) else obj

    manifest = tmp_path / "example/tests/manifests/external.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"name": "external", "family": "example", "task": task,
        "precision": "fp32", "bundle": "model.bundle", "testcases": [{"name": "case", **assets(template)}]}))
    bundle = tmp_path / "model.bundle"
    bundle.touch()
    data = tmp_path / "records.json"
    data.write_text(json.dumps([{"request": assets(record)}]))
    args = ["run", "--model", "external", "--manifest-root", str(tmp_path),
            "--bundle", str(bundle), "--no-build", "--dry-run", "--data", str(data)]
    if expected is None:
        with pytest.raises(SystemExit):
            main(args)
        assert "trtmc-bench: error:" in capsys.readouterr().err
    else:
        assert main(args) == 0
        case = json.loads(capsys.readouterr().out)[0]
        request = case["request"]
        for key, value in assets(expected).items():
            assert request[key] == value
        # The worker sees resolved operands and receives no leftover manifest aliases.
        assert not (set(record) - set(expected)) & set(request)


@pytest.mark.parametrize("record", [
    {"prompt": "record"}, {"test_prompt": "record"},
    {"prompt_repeat": {"text": "record", "count": 1}},
])
def test_external_prompt_spelling_has_the_same_precedence_over_cli_overrides(record, tmp_path, capsys):
    manifest = tmp_path / "example/tests/manifests/external.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"name": "external", "family": "example", "task": "text_to_image",
                                    "precision": "fp32", "bundle": "model.bundle",
                                    "testcases": [{"name": "case", "prompt": "template"}]}))
    bundle = tmp_path / "model.bundle"
    bundle.touch()
    data = tmp_path / "records.json"
    data.write_text(json.dumps([{"request": record}]))
    assert main(["run", "--model", "external", "--manifest-root", str(tmp_path), "--bundle", str(bundle),
                 "--data", str(data), "--no-build", "--dry-run", "--set", 'request.prompt="cli"',
                 "--sweep", "measurement.warmup=0,2"]) == 0
    cases = json.loads(capsys.readouterr().out)
    assert [c["request"]["prompt"] for c in cases] == ["record", "record"]
    assert [c["measurement"]["warmup"] for c in cases] == [0, 2]
    assert all("prompt_repeat" not in c["request"] and "test_prompt" not in c["request"] for c in cases)


@pytest.mark.parametrize("spelling", ["image_path", "image"])
def test_resolve_case_retains_normalized_record_asset_for_each_spelling(spelling, tmp_path):
    manifest = tmp_path / "example/tests/manifests/external.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"name": "external", "family": "example", "task": "monocular_depth",
                                    "precision": "fp32", "bundle": "model.bundle",
                                    "testcases": [{"name": "case", "test_image": "missing"}]}))
    asset = manifest.parent.parent / "actual.png"
    asset.touch()
    model = ManifestCatalog(tmp_path).resolve("external")
    case = resolve_case(model, tmp_path / "model.bundle", external_request={spelling: asset.name})
    assert case.request == {"image_path": str(asset)}
    assert case.sources["image_path"] == "external record"


def test_tracking_and_pose_rates_count_actual_output_units() -> None:
    masks = reduce_metrics("track_masks", [{"runtime_e2e_wall_ms": 100.0, "tracked_frames": 5, "mask_elements": 30}])
    assert masks["frames_per_s"] == 50.0 and masks["mask_elements_per_s"] == 300.0
    pose = reduce_metrics("refine_pose", [{"runtime_e2e_wall_ms": 100.0, "refined_hypotheses": 2,
                                           "refinement_ms": 2.0, "scoring_ms": 1.0}])
    assert pose["hypotheses_per_s"] == 20.0
    assert pose["reported_stages_ms"]["scoring_ms"]["p50"] == 1.0
    tracking = reduce_metrics("track_pose", [{"runtime_e2e_wall_ms": 100.0, "pose_updates": 2}])
    assert tracking["pose_updates_per_s"] == 20.0


@pytest.mark.parametrize("task,operation,case,expected", [
    ("text_to_image", "generate_image", {"prompt": ""}, {"prompt": "", "media_type": "image"}),
    ("images_text_to_image_edit", "generate_image", {"prompt": "edit", "image": "image.ppm"},
     {"prompt": "edit", "image_path": "image.ppm", "media_type": "image"}),
    ("batch_text_to_image", "generate_image", {"inputs": {"batch_prompts": ["a", "b"]}},
     {"prompt": ["a", "b"], "media_type": "image"}),
    ("text_to_video", "generate_image", {"prompt": "video"}, {"prompt": "video", "media_type": "video"}),
    ("image_text_action_to_video", "generate_image", {"prompt": "", "image": "image.ppm",
     "action": "", "camera_intrinsics": [10, 20.5, 0, 0]},
     {"prompt": "", "image_path": "image.ppm", "action": "", "camera_intrinsics": [10, 20.5, 0, 0], "media_type": "video"}),
    ("image_to_class_scores", "classify", {"test_image": "image.ppm"}, {"image_path": "image.ppm"}),
    ("image_to_token_and_pooled_features", "extract_features", {"image": "image.ppm"}, {"image_path": "image.ppm"}),
    ("image_to_token_features", "extract_features", {"image": "image.ppm"}, {"image_path": "image.ppm"}),
    ("image_to_pooled_features", "extract_features", {"image": "image.ppm"}, {"image_path": "image.ppm"}),
    ("image_to_spatial_features", "extract_features", {"image": "image.ppm"}, {"image_path": "image.ppm"}),
    ("image_to_semantic_segmentation", "segment", {"image": "image.ppm"}, {"image_path": "image.ppm"}),
    ("image_points_to_masks", "segment", {"image": "image.ppm"}, {"image_path": "image.ppm"}),
    ("image_text_to_instance_masks", "segment_prompted", {"image": "image.ppm", "prompt": "cup"},
     {"image_path": "image.ppm", "prompt": "cup"}),
    ("image_text_to_boxes", "detect_prompted", {"image": "image.ppm", "prompt": "a car."},
     {"image_path": "image.ppm", "prompt": "a car."}),
    ("stereo_images_to_disparity", "disparity", {"inputs": {"left_image": "image.ppm", "right_image": "second.ppm"}},
     {"left_image_path": "image.ppm", "right_image_path": "second.ppm"}),
    ("text_to_pooled_features", "encode", {"prompt": "text"}, {"prompt": "text"}),
    ("text_to_token_features", "encode", {"prompt": "text"}, {"prompt": "text"}),
    ("text_to_embedding", "embed", {"prompt": "text"}, {"prompt": "text"}),
    ("text_query_documents_to_relevance", "rerank", {"inputs": {"query": "q", "documents": ["b", "a", ""]}},
     {"query": "q", "documents": ["b", "a", ""]}),
    ("image_state_to_action_chunk", "control", {"inputs": {"image": "image.ppm", "state": "state.f32"}},
     {"image_path": "image.ppm", "state_path": "state.f32"}),
])
def test_remaining_semantic_routes_have_only_required_inputs(
    sdk_assets: Path, task: str, operation: str, case: dict, expected: dict
) -> None:
    expected = {
        key: str(sdk_assets / value) if key.endswith("_path") else value
        for key, value in expected.items()
    }
    resolved = resolve_task_case(task, case, sdk_assets)
    assert resolved.operation == operation
    assert resolved.request == expected
    if "media_type" in expected:
        assert resolved.sources["media_type"] == "task default"


def test_semantic_media_preserves_explicit_controls_and_order(sdk_assets: Path) -> None:
    case = {
        "prompt": "edit", "inputs": {"image_paths": ["second.ppm", "image.ppm"], "num_sampling_steps": 2.75},
        "seed": -1, "negative_prompt": "", "height": 0, "width": "wrong",
        "guidance_scale": False, "cfg_scale": 0.0, "batch_size": 1,
        "initial_latents_path": "latents.f32", "media_type": "image",
        "config": {"family_switch": False, "family_zero": 0},
    }
    value = resolve_task_case("images_text_to_image_edit", case, sdk_assets)
    assert value.request["image_paths"] == [str(sdk_assets / "second.ppm"), str(sdk_assets / "image.ppm")]
    assert value.request["initial_latents_path"] == str(sdk_assets / "latents.f32")
    assert value.request["num_steps"] == 2.75
    assert value.request["guidance_scale"] is False
    assert value.request["width"] == "wrong"
    assert value.request["negative_prompt"] == ""
    assert value.request["seed"] == -1
    assert value.request["config"] == {"family_switch": False, "family_zero": 0}
    assert value.sources["media_type"] == "family manifest"
    assert "task_prompt" not in value.request


def test_in_context_image_edit_sends_its_task_prompt(sdk_assets: Path) -> None:
    case = {"prompt": "edit", "task_prompt": "Each row recolors [IMAGE1].", "inputs": {"image_paths": ["image.ppm", "second.ppm"]}}
    value = resolve_task_case("images_text_to_image_edit", case, sdk_assets)
    assert value.request["task_prompt"] == "Each row recolors [IMAGE1]."
    assert value.request["image_paths"] == [str(sdk_assets / "image.ppm"), str(sdk_assets / "second.ppm")]


def test_semantic_world_does_not_omit_explicit_frame_count(sdk_assets: Path) -> None:
    base = {"prompt": "move", "image": "image.ppm", "action": "w-2",
            "camera_intrinsics": [1, 0, 0, 0, 2.5, 0, 0, 0, 1]}
    absent = resolve_task_case("image_text_action_to_video", base, sdk_assets).request
    assert "num_frames" not in absent and "num_steps" not in absent and "fps" not in absent
    value = resolve_task_case("image_text_action_to_video", {
        **base, "inputs": {"num_frames": 0, "num_inference_steps": "bad", "fps": 2.5},
        "translation_speed": 0.0, "rotation_speed_deg": 1.5, "no_action_overlay": False,
        "initial_latents_path": "latents.f32",
    }, sdk_assets).request
    assert value["num_frames"] == 0 and value["num_steps"] == "bad" and value["fps"] == 2.5
    assert "translation_speed" not in value and "rotation_speed_deg" not in value
    assert "no_action_overlay" not in value
    assert value["camera_intrinsics"] == base["camera_intrinsics"]
    assert value["initial_latents_path"] == str(sdk_assets / "latents.f32")


@pytest.mark.parametrize("name,value", [
    ("translation_speed", 0.0), ("rotation_speed_deg", 0.0), ("fps", 0),
    ("flow_shift", 0.0), ("no_action_overlay", False),
])
@pytest.mark.parametrize("source", ["inputs", "config", "override", "nested_override"])
def test_semantic_world_preserves_explicit_controls_for_native_rejection(
    tmp_path: Path, name: str, value, source: str,
) -> None:
    model = ManifestCatalog(REPO / "families").resolve("sana-wm-bidirectional")
    testcase = dict(model.testcases[0])
    overrides = {}
    if source in {"inputs", "config"}:
        testcase[source] = {**testcase.get(source, {}), name: value}
    elif source == "override":
        overrides[f"request.{name}"] = value
    else:
        overrides["request.config"] = {name: value}
    model = replace(model, testcases=(testcase,))
    case = resolve_case(model, tmp_path / "model.bundle", selected_task="image_text_action_to_video",
                        overrides=overrides)
    # These names are not input exemptions; native sdk_config still rejects them.
    request = case.request["config"] if source in {"config", "nested_override"} else case.request
    assert request[name] == value and type(request[name]) is type(value)
    assert name not in (case.request if source in {"config", "nested_override"} else case.request.get("config", {}))


def test_semantic_world_still_rejects_explicit_flat_nested_duplicates(sdk_assets: Path) -> None:
    with pytest.raises(BenchmarkError, match="duplicate flat/nested family Config"):
        resolve_task_case("image_text_action_to_video", {
            "prompt": "move", "image": "image.ppm", "action": "w-2", "camera_intrinsics": [],
            "flow_shift": 9.8, "inputs": {"flow_shift": 0.0}, "config": {"flow_shift": 0.0},
        }, sdk_assets)


@pytest.mark.parametrize("task,inputs", [
    ("text_to_image", {"prompt": "image"}),
    ("images_text_to_image_edit", {"prompt": "edit", "image": "image.ppm"}),
    ("batch_text_to_image", {"prompt": ["a", "b"]}),
    ("text_to_video", {"prompt": "video"}),
    ("image_text_action_to_video", {"prompt": "move", "image": "image.ppm",
                                   "action": "w-2", "camera_intrinsics": [10, 20.5, 0, 0]}),
    ("image_to_boxes", {"image": "image.ppm"}),
])
@pytest.mark.parametrize("controls", [
    {},
    {"height": 0, "width": 0, "num_frames": 0},
    {"height": None, "width": False, "num_frames": "wrong"},
    {"config": {"height": 0, "width": 0, "num_frames": 0, "family_switch": False}},
    {"height": 16, "width": 32, "num_frames": 7},
])
@pytest.mark.parametrize("explicit_task", [False, True])
def test_catalog_keeps_semantic_requests_separate_from_build_dimensions(
    sdk_assets: Path, task: str, inputs: dict, controls: dict, explicit_task: bool,
) -> None:
    testcase = {"name": "semantic", **inputs, **controls}
    model = replace(
        ManifestCatalog(REPO / "families").resolve("pixart-sigma-1024-l0"),
        task="image_generation" if explicit_task else task,
        manifest_path=sdk_assets / "manifests/model.json",
        testcases=(testcase,),
        build_settings={"image_height": 704, "image_width": 1280, "video_num_frames": 321},
    )
    expected = resolve_task_case(task, testcase, sdk_assets)
    resolved = resolve_case(
        model, sdk_assets / "model.bundle", selected_task=task if explicit_task else None,
    )
    assert resolved.request == expected.request
    assert resolved.effective_task == task
    if "media_type" in expected.request:
        assert resolved.request["media_type"] == expected.request["media_type"]
    assert model.build_settings == {"image_height": 704, "image_width": 1280, "video_num_frames": 321}


@pytest.mark.parametrize("selector,legacy_task", [
    ("pixart-sigma-1024-l0", "image_generation"),
    ("qwen-image-edit-2511", "image_edit"),
    ("flux-schnell-l0-batch2", "image_generation_batch"),
    ("sana-wm-bidirectional", "world_model_generation"),
])
def test_catalog_preserves_legacy_media_build_workload(
    tmp_path: Path, selector: str, legacy_task: str,
) -> None:
    model = replace(ManifestCatalog(REPO / "families").resolve(selector), task=legacy_task)
    expected = dict(resolve_task_case(
        model.task, model.testcases[0], model.manifest_path.parent.parent,
    ).request)
    expected.update(height=model.build_settings["image_height"], width=model.build_settings["image_width"])
    if "video_num_frames" in model.build_settings:
        expected.update(num_frames=model.build_settings["video_num_frames"], media_type="video")
    assert resolve_case(model, tmp_path / "model.bundle", selected_task=legacy_task).request == expected


def test_catalog_detection_keeps_image_input_without_build_dimensions(tmp_path: Path) -> None:
    model = ManifestCatalog(REPO / "families").resolve("detr-resnet-50")
    expected = resolve_task_case(model.task, model.testcases[0], model.manifest_path.parent.parent).request
    resolved = resolve_case(model, tmp_path / "model.bundle")
    assert resolved.request == expected
    assert Path(resolved.request["image_path"]).is_file()
    assert "height" not in resolved.request and "width" not in resolved.request
    assert model.build_settings["image_height"] == 1333
    assert model.build_settings["image_width"] == 1333


@pytest.mark.parametrize("controls", [{}, {"height": 0, "width": 0}, {"config": {"height": 0, "width": 0}}])
@pytest.mark.parametrize("selector,task,height,width,frames", [
    ("pixart-sigma-1024-l0", "text_to_image", 512, 512, None),
    ("ltx-video-l0", "text_to_video", 256, 256, 9),
])
def test_semantic_build_dimensions_stay_in_builder_flags(
    tmp_path: Path, controls: dict, selector: str, task: str, height: int, width: int, frames: int | None,
) -> None:
    original = ManifestCatalog(REPO / "families").resolve(selector)
    model = replace(original, task=task, testcases=({**original.testcases[0], **controls},))
    case = resolve_case(model, tmp_path / "model.bundle")
    before = dict(case.request)
    command = _build_command(model, tmp_path / "checkpoint", tmp_path / "model.bundle", (case,))
    assert command[command.index("--image-height") + 1] == str(height)
    assert command[command.index("--image-width") + 1] == str(width)
    if frames is not None:
        assert command[command.index("--video-num-frames") + 1] == str(frames)
    assert case.request == before
    assert "num_frames" not in case.request


def test_semantic_image_batch_keeps_signed_seeds_and_item_config(sdk_assets: Path) -> None:
    config = [{"quality": 0, "normalize": False}, {"quality": 2.75, "empty": ""}]
    value = resolve_task_case("batch_text_to_image", {
        "inputs": {"batch_prompts": ["a", ""], "batch_seeds": [-1, 2**40], "item_configs": config},
        "batch_size": 2, "guidance_scale": 0.0, "config": {"steps": 4},
    }, sdk_assets).request
    assert value == {"prompt": ["a", ""], "media_type": "image", "batch_size": 2,
                     "seeds": [-1, 2**40], "item_configs": config, "guidance_scale": 0.0,
                     "config": {"steps": 4}}
    default = resolve_task_case("batch_text_to_image", {"prompt": ["a", "b"]}, sdk_assets).request
    assert "seeds" not in default and "seed" not in default and "item_configs" not in default


@pytest.mark.parametrize("change", [
    {"seed": 1, "seeds": [1, 2]},
    {"seeds": [1, 2], "config": {"seed": 1}},
    {"seeds": [1, 2], "item_configs": [{"seed": 1}, {}]},
    {"guidance_scale": 1.0, "item_configs": [{}, {"guidance_scale": 1.0}]},
    {"config": {"x": False}, "item_configs": [{"x": False}, {}]},
    {"num_steps": 3, "config": {"num_steps": 3}},
    {"num_steps": 3, "inputs": {"num_inference_steps": 3}},
    {"guidance_scale": 1.0, "inputs": {"guidance_scale": 1.0}},
])
def test_semantic_duplicate_controls_are_errors_not_overrides(sdk_assets: Path, change: dict) -> None:
    with pytest.raises(BenchmarkError, match="duplicate"):
        resolve_task_case("batch_text_to_image", {"prompt": ["a", "b"], **change}, sdk_assets)


@pytest.mark.parametrize("seeds", [[1], [1, 2, 3], [True, 2], [1.5, 2], ["1", 2], [2**63, 2], [-(2**63)-1, 2], None])
def test_semantic_batch_seed_shape_and_integer_domain(sdk_assets: Path, seeds) -> None:
    with pytest.raises(BenchmarkError, match="signed 64-bit integer"):
        resolve_task_case("batch_text_to_image", {"prompt": ["a", "b"], "seeds": seeds}, sdk_assets)


@pytest.mark.parametrize("configs", [[], [{}], [{}, {}, {}], [None, {}], [[], {}], {}])
def test_semantic_item_config_requires_one_object_per_prompt(sdk_assets: Path, configs) -> None:
    with pytest.raises(BenchmarkError, match="one object per prompt"):
        resolve_task_case("batch_text_to_image", {"prompt": ["a", "b"], "item_configs": configs}, sdk_assets)


@pytest.mark.parametrize("task,case,count", [
    ("text_to_image", {"prompt": "x"}, 2),
    ("text_to_video", {"prompt": "x"}, 0),
    ("image_to_class_scores", {"image": "image.ppm"}, True),
    ("stereo_images_to_disparity", {"left_image": "image.ppm", "right_image": "second.ppm"}, 1.0),
    ("images_text_to_image_edit", {"prompt": "x", "images": ["image.ppm", "second.ppm"]}, 2),
    ("text_query_documents_to_relevance", {"query": "x", "documents": ["a", "b"]}, 2),
    ("batch_text_to_image", {"prompt": ["a", "b"]}, 1),
])
def test_semantic_batch_count_is_request_count_not_frames_or_documents(
    sdk_assets: Path, task: str, case: dict, count
) -> None:
    with pytest.raises(BenchmarkError, match="actual request count"):
        resolve_task_case(task, {**case, "batch_size": count}, sdk_assets)


@pytest.mark.parametrize("role", ["default", "query", "document"])
def test_semantic_embedding_role_is_typed(sdk_assets: Path, role: str) -> None:
    value = resolve_task_case("text_to_embedding", {"prompt": "x", "inputs": {"role": role}}, sdk_assets)
    assert value.request == {"prompt": "x", "role": role}


@pytest.mark.parametrize("task,role", [("text_to_embedding", 1), ("text_to_embedding", "title"), ("text_to_token_features", "query")])
def test_semantic_embedding_role_cannot_change_encoder_semantics(sdk_assets: Path, task: str, role) -> None:
    with pytest.raises(BenchmarkError, match="embedding role"):
        resolve_task_case(task, {"prompt": "x", "role": role}, sdk_assets)


def test_semantic_point_input_keeps_types_and_requires_prompted_operation(sdk_assets: Path) -> None:
    case = {"image": "image.ppm", "inputs": {"point_x": 0, "point_y": 1.0, "is_foreground": False}}
    value = resolve_task_case("image_points_to_masks", case, sdk_assets, operation="segment_prompted")
    assert value.operation == "segment_prompted"
    assert value.request == {"image_path": str(sdk_assets / "image.ppm"), "point_x": 0, "point_y": 1.0, "is_foreground": False}
    with pytest.raises(BenchmarkError, match="center helper"):
        resolve_task_case("image_points_to_masks", case, sdk_assets)


@pytest.mark.parametrize("controls", [
    {"point_x": "0.5"}, {"point_y": True}, {"point_x": float("nan")},
    {"point_y": float("inf")}, {"is_foreground": "false"}, {"is_foreground": 1}, {"prompt": "text"},
])
def test_semantic_point_input_rejects_coercion_and_text_conflict(sdk_assets: Path, controls: dict) -> None:
    with pytest.raises(BenchmarkError):
        resolve_task_case("image_points_to_masks", {"image": "image.ppm", **controls}, sdk_assets,
                          operation="segment_prompted")


def test_semantic_points_preserve_finite_outside_image_fractions(sdk_assets: Path) -> None:
    value = resolve_task_case("image_points_to_masks", {
        "image": "image.ppm", "point_x": -0.25, "point_y": 1.1, "is_foreground": False,
    }, sdk_assets, operation="segment_prompted")
    assert value.request["point_x"] == -0.25
    assert value.request["point_y"] == 1.1
    assert value.request["is_foreground"] is False


def test_semantic_rerank_accepts_empty_document_list_without_native_batch_claim(sdk_assets: Path) -> None:
    value = resolve_task_case("text_query_documents_to_relevance", {
        "inputs": {"query": "q", "documents": []}, "batch_size": 1,
    }, sdk_assets)
    assert value.operation == "rerank"
    assert value.request == {"query": "q", "documents": [], "batch_size": 1}
    # This is one list-scoring request, including when that list is empty.
    with pytest.raises(BenchmarkError, match="actual request count 1"):
        resolve_task_case("text_query_documents_to_relevance", {
            "query": "q", "documents": [], "batch_size": 0,
        }, sdk_assets)
    # The existing legacy helper's narrower historical behavior is unchanged.
    with pytest.raises(BenchmarkError, match="non-empty inputs.documents"):
        resolve_task_case("reranking", {"inputs": {"query": "q", "documents": []}}, sdk_assets)


@pytest.mark.parametrize("task,case", [
    ("text_to_image", {"prompt": "x", "media_type": "video"}),
    ("text_to_video", {"prompt": "x", "media_type": "image"}),
    ("text_to_image", {"prompt": "x", "image": "image.ppm"}),
    ("text_to_image", {"prompt": "x", "action": "w"}),
    ("text_to_image", {"prompt": "x", "batch_prompts": ["a"]}),
    ("images_text_to_image_edit", {"prompt": "x", "image": "image.ppm", "images": ["second.ppm"]}),
    ("batch_text_to_image", {"prompt": ["x"], "initial_latents_path": "latents.f32"}),
    ("batch_text_to_image", {"prompt": ["x"], "prompt_repeat": {"text": "a", "count": 1}}),
    ("image_text_to_instance_masks", {"prompt": "x", "image": "image.ppm", "point_x": 0.5}),
    ("text_query_documents_to_relevance", {"query": "x", "documents": ["a", 7]}),
    ("image_state_to_action_chunk", {"image": "image.ppm", "state": "missing.f32"}),
])
def test_semantic_routes_reject_conflicting_or_missing_operands(sdk_assets: Path, task: str, case: dict) -> None:
    with pytest.raises(BenchmarkError):
        resolve_task_case(task, case, sdk_assets)


@pytest.mark.parametrize("camera", [[True, 1, 2, 3], ["1", 2, 3, 4], [float("inf"), 2, 3, 4], "1,2,3,4", None])
def test_semantic_world_intrinsics_are_numbers_not_coerced_values(sdk_assets: Path, camera) -> None:
    with pytest.raises(BenchmarkError, match="numeric array"):
        resolve_task_case("image_text_action_to_video", {
            "prompt": "x", "image": "image.ppm", "action": "w", "camera_intrinsics": camera,
        }, sdk_assets)


def test_semantic_prompt_file_and_repeat_preserve_string_contract(sdk_assets: Path) -> None:
    (sdk_assets / "prompt.json").write_text(json.dumps({"prompt": "a\u0000b"}))
    assert resolve_task_case("text_to_image", {"prompt_file": "prompt.json"}, sdk_assets).request["prompt"] == "a\0b"
    repeat = {"text": "a", "separator": ":", "suffix": "!", "count": 2}
    assert resolve_task_case("text_to_embedding", {"prompt_repeat": repeat}, sdk_assets).request["prompt"] == "a:a!"
    for invalid in ({**repeat, "count": 2.5}, {**repeat, "count": True}, {**repeat, "text": 17}):
        with pytest.raises(BenchmarkError):
            resolve_task_case("text_to_embedding", {"prompt_repeat": invalid}, sdk_assets)
    with pytest.raises(BenchmarkError, match="duplicate"):
        resolve_task_case("text_to_image", {"prompt": "x", "inputs": {"prompt": "x"}}, sdk_assets)
    (sdk_assets / "prompt.json").write_text(json.dumps({"prompt": 17}))
    with pytest.raises(BenchmarkError, match="string prompt"):
        resolve_task_case("text_to_image", {"prompt_file": "prompt.json"}, sdk_assets)


def test_stereo_benchmark_uses_family_owned_images(tmp_path: Path) -> None:
    model = ManifestCatalog(REPO / "families").resolve("fast-foundation-stereo")
    case = resolve_case(model, tmp_path / "model.bundle")
    assert Path(case.request["left_image_path"]).is_file()
    assert Path(case.request["right_image_path"]).is_file()


def test_robot_control_benchmark_uses_family_owned_observation(tmp_path: Path) -> None:
    model = ManifestCatalog(REPO / "families").resolve("act-aloha-sim-transfer-cube")
    case = resolve_case(model, tmp_path / "model.bundle")
    assert case.operation == "control"
    assert Path(case.request["image_path"]).is_file()
    assert Path(case.request["state_path"]).is_file()


def test_build_command_is_the_current_closed_build_request(tmp_path: Path) -> None:
    manifest_path = tmp_path / "model.json"
    manifest_path.write_text(json.dumps({
        "name": "example-model", "bundle": "model.bundle", "family": "example_owner",
        "task": "text_continuation", "precision": "fp32",
        "testcases": [{"name": "example", "prompt": "Hello"}],
    }))
    model = ManifestCatalog(tmp_path).resolve(str(manifest_path))
    case = resolve_case(model, tmp_path / "model.bundle")
    command = _build_command(model, tmp_path / "checkpoint", tmp_path / "model.bundle", (case,))
    assert command[:4] == (
        sys.executable,
        "-m",
        "tensorrt_model_connect",
        "build",
    )
    assert "--family" not in command
    assert command[command.index("--task") + 1] == "text_continuation"
    joined = " ".join(command).lower()
    assert "profile" not in joined
    assert "source-revision" not in joined


def test_build_command_passes_manifest_backend_and_dynamic_kv_cache(tmp_path: Path) -> None:
    manifest = json.loads(
        (REPO / "families/llama/tests/manifests/minitron-4b-width-l0.json").read_text()
    )
    manifest["backend"] = "trt_rtx"
    manifest_path = tmp_path / "model.json"
    manifest_path.write_text(json.dumps(manifest))
    model = ManifestCatalog(tmp_path).resolve(str(manifest_path))

    assert model.build_settings["backend"] == "trt_rtx"
    assert model.build_settings["dynamic_kv_cache"] is True
    case = resolve_case(model, tmp_path / "model.bundle")

    command = _build_command(model, tmp_path / "checkpoint", tmp_path / "model.bundle", (case,))

    # Declared family commands serialize scalar flags as --name=value.
    if "--backend=trt_rtx" not in command:
        assert command[command.index("--backend") + 1] == "trt_rtx"
    assert command.count("--dynamic-kv-cache") == 1


def test_direct_model_descriptor_does_not_require_a_catalog(tmp_path: Path) -> None:
    source = REPO / "families/gpt2/tests/manifests/gpt2-125m.json"
    descriptor = tmp_path / "model.json"
    descriptor.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")

    model = ManifestCatalog().resolve(str(descriptor))

    assert model.name == "gpt2-125m"


def test_bundle_builder_uses_core_model_resolution(tmp_path: Path, monkeypatch) -> None:
    model = ManifestCatalog(REPO / "families").resolve("distilgpt2")
    case = resolve_case(model, tmp_path / "model.bundle")
    checkpoint = tmp_path / "resolved-checkpoint"
    checkpoint.mkdir()
    calls = []

    def resolve_model(value: str, revision: str | None) -> Path:
        calls.append((value, revision))
        return checkpoint

    monkeypatch.setattr(benchmark_builder, "_resolve_model", resolve_model)
    plan = BundleBuilder(tmp_path / "cache")._plan(model, (case,))

    assert calls == [(model.hf_id, model.hf_revision or None)]
    assert plan.model_dir == checkpoint


@pytest.mark.parametrize("selector", ["model", "family", "default"])
def test_bundle_builder_keeps_explicit_model_dir_cli_behavior(
    tmp_path: Path, monkeypatch, selector: str
) -> None:
    model = ManifestCatalog(REPO / "families").resolve("distilgpt2")
    case = resolve_case(model, tmp_path / "model.bundle")
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    calls = []

    def resolve_model(value: str, revision: str | None) -> Path:
        calls.append((value, revision))
        return Path(value)

    monkeypatch.setattr(benchmark_builder, "_resolve_model", resolve_model)
    key = {"model": model.name, "family": model.family, "default": ""}[selector]
    plan = BundleBuilder(tmp_path / "cache", model_dirs={key: checkpoint})._plan(model, (case,))

    assert calls == [(str(checkpoint.resolve()), None)]
    assert plan.model_dir == checkpoint.resolve()


def test_bundle_builder_has_no_second_model_resolver() -> None:
    source = (REPO / "apps/benchmark/trtmc_benchmark/builder.py").read_text()
    assert "snapshot_download" not in source
    assert "_MODEL_DIR" not in source
    assert "repository / model.hf_id" not in source


def _worker(tmp_path: Path) -> Path:
    path = tmp_path / "worker"
    path.write_text(
        """#!/usr/bin/env python3
import json, sys
request = json.load(open(sys.argv[sys.argv.index('--request') + 1]))
output = sys.argv[sys.argv.index('--output') + 1]
count = request['measurement']['iterations']
result = {
  'schema_version': 'trtmc.benchmark-worker-result/v2',
  'status': 'completed',
  'case_name': request['case_name'],
  'operation': request['operation'],
  'timing_scope': 'public_task_call_wall',
  'asset_loading_included': request['measurement']['asset_loading_included'],
  'load_ms': 1.0,
  'observations': [
    {'runtime_e2e_wall_ms': 2.0, 'output_tokens': 3, 'prefill_ms': 0.5, 'decode_ms': 1.0}
    for _ in range(count)
  ],
  'output_summary': {'text': 'ok'},
}
json.dump(result, open(output, 'w'))
"""
    )
    path.chmod(0o755)
    return path


def test_service_runs_worker_and_writes_reports(tmp_path: Path) -> None:
    model = ManifestCatalog(REPO / "families").resolve("distilgpt2")
    bundle = tmp_path / "model.bundle"
    bundle.write_bytes(b"bundle")
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    case = resolve_case(
        model,
        bundle,
        overrides={"measurement.warmup": 0, "measurement.iterations": 2, "telemetry.gpu": "off"},
    ).with_values(runtime_root=runtime)
    output = tmp_path / "results"
    result = BenchmarkService(_worker(tmp_path)).run((case,), output)
    assert result["status"] == "completed"
    assert result["cells"][0]["metrics"]["latency_ms"]["p50"] == 2.0
    assert result["cells"][0]["samples_ms"] == [2.0, 2.0]
    assert (output / "result.json").is_file()
    assert (output / "report.html").is_file()


def _time_limited_worker(tmp_path: Path, *, limited: bool) -> Path:
    path = tmp_path / "limited-worker"
    path.write_text(
        f"""#!/usr/bin/env python3
import json, sys
request = json.load(open(sys.argv[sys.argv.index('--request') + 1]))
output = sys.argv[sys.argv.index('--output') + 1]
json.dump({{
  'schema_version': 'trtmc.benchmark-worker-result/v2',
  'status': 'completed',
  'case_name': request['case_name'],
  'operation': request['operation'],
  'timing_scope': 'public_task_call_wall',
  'asset_loading_included': False,
  'time_budget_s': request['measurement']['time_budget_s'],
  'warmup': 1,
  'iterations': 2,
  'time_limited': {limited!r},
  'observations': [
    {{'runtime_e2e_wall_ms': ms, 'output_tokens': 3, 'prefill_ms': 0.5, 'decode_ms': 1.0}}
    for ms in (5.0, 7.0)
  ],
  'output_summary': {{}},
}}, open(output, 'w'))
"""
    )
    path.chmod(0o755)
    return path


@pytest.mark.parametrize("limited", [True, False])
def test_service_keeps_the_calls_a_time_budget_allowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limited: bool
) -> None:
    model = ManifestCatalog(REPO / "families").resolve("distilgpt2")
    bundle = tmp_path / "model.bundle"
    bundle.write_bytes(b"bundle")
    case = resolve_case(
        model,
        bundle,
        overrides={"measurement.warmup": 5, "measurement.iterations": 10, "telemetry.gpu": "off"},
    ).with_values(runtime_root=tmp_path)
    monkeypatch.setenv("TRTMC_BENCH_WORKER_TIMEOUT_S", "1000")
    result = BenchmarkService(_time_limited_worker(tmp_path, limited=limited)).run(
        (case,), tmp_path / "results"
    )
    cell = result["cells"][0]
    if not limited:
        # Without the time limit, fewer calls than requested is a worker error.
        assert cell["status"] == "failed"
        assert "measurement.iterations" in cell["error"]
        return
    assert cell["status"] == "completed"
    assert cell["samples_ms"] == [5.0, 7.0]
    assert (cell["warmup"], cell["iterations"], cell["time_limited"]) == (1, 2, True)
    request = json.loads((tmp_path / "results" / cell["artifact_dir"] / "resolved-case.json").read_text())
    assert request["measurement"]["iterations"] == 10


def test_worker_request_carries_the_time_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import trtmc_benchmark.worker as worker_module

    model = ManifestCatalog(REPO / "families").resolve("distilgpt2")
    case = resolve_case(model, tmp_path / "model.bundle").with_values(runtime_root=tmp_path)
    seen = {}

    def invoke(command, **kwargs):
        seen.update(json.loads(Path(command[command.index("--request") + 1]).read_text()))
        seen["timeout"] = kwargs["timeout"]
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setenv("TRTMC_BENCH_WORKER_TIMEOUT_S", "1800")
    monkeypatch.setattr(worker_module.subprocess, "run", invoke)
    with pytest.raises(BenchmarkError, match="timed out after 1800s"):
        worker_module.run_worker(case, tmp_path, Path("unused-worker"))
    # The calls must end before the kill, with time left to write the result.
    assert seen["timeout"] == 1800
    assert seen["measurement"]["time_budget_s"] == pytest.approx(1530.0)


def test_case_resolution_rejects_unknown_telemetry_override(tmp_path: Path) -> None:
    model = ManifestCatalog(REPO / "families").resolve("distilgpt2")

    with pytest.raises(BenchmarkError, match="unknown telemetry field"):
        resolve_case(
            model,
            tmp_path / "model.bundle",
            overrides={"telemetry.typo": 100},
        )


def test_metrics_keep_task_specific_rates() -> None:
    metrics = reduce_metrics(
        "generate_audio",
        [
            {
                "runtime_e2e_wall_ms": 100.0,
                "output_audio_seconds": 0.2,
                "output_samples": 4800,
            }
        ],
    )
    assert metrics["audio_seconds_per_s"] == pytest.approx(2.0)
    assert metrics["realtime_factor"] == pytest.approx(0.5)


def test_collection_rejects_duplicate_run_id_without_content_fingerprints(
    tmp_path: Path,
) -> None:
    for name in ("a", "b"):
        root = tmp_path / name
        root.mkdir()
        (root / "result.json").write_text(
            json.dumps(
                {
                    "schema_version": "trtmc.benchmark-run/v2",
                    "run_id": "same",
                    "status": "completed",
                    "cells": [],
                }
            )
        )
    with pytest.raises(BenchmarkError, match="duplicate run_id"):
        generate_collection_report((tmp_path,), tmp_path / "report")


def test_cli_dry_run_uses_explicit_bundle_without_runtime(tmp_path: Path, capsys) -> None:
    bundle = tmp_path / "model.bundle"
    bundle.write_bytes(b"bundle")
    assert (
        main(
            [
                "run",
                "--model",
                "distilgpt2",
                "--manifest-root",
                str(REPO / "families"),
                "--bundle",
                str(bundle),
                "--dry-run",
                "--no-build",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload[0]["operation"] == "generate"
    assert payload[0]["bundle_is_explicit"] is True


@pytest.mark.parametrize("task", ["text_generation", "text_continuation"])
def test_prepare_only_checks_explicit_bundle_identity_without_loading_a_model(
    tmp_path: Path, monkeypatch, capsys, task: str
) -> None:
    bundle = tmp_path / "model.bundle"
    bundle.write_bytes(b"user bundle")
    commands = []

    def inspect(command, **options):
        commands.append(command)
        assert options["timeout"] == 30
        return subprocess.CompletedProcess(
            command, 0, json.dumps({"family": "gpt2", "task": task}), ""
        )

    monkeypatch.setattr(benchmark_builder.subprocess, "run", inspect)
    arguments = [
        "run", "--model", "distilgpt2", "--manifest-root", str(REPO / "families"),
        "--bundle", str(bundle), "--prepare-only", "--no-build",
    ]
    if task == "text_continuation":
        assert main(arguments) == 0
        assert json.loads(capsys.readouterr().out)["bundles"][0]["status"] == "reused"
    else:
        with pytest.raises(SystemExit) as error:
            main(arguments)
        assert error.value.code == 2
        assert "bundle identity mismatch" in capsys.readouterr().err
    assert commands == [[sys.executable, "-m", "tensorrt_model_connect", "inspect", str(bundle)]]
    assert bundle.read_bytes() == b"user bundle"


@pytest.mark.parametrize("matches", [True, False])
def test_prepare_only_binds_an_explicit_bundle_to_the_manifest_checkpoint(
    tmp_path: Path, monkeypatch, capsys, matches: bool
) -> None:
    model = ManifestCatalog(REPO / "families").resolve("distilgpt2")
    bundle = tmp_path / "model.bundle"
    bundle.write_bytes(b"user bundle")
    revision = model.hf_revision if matches else "b" * 40
    provenance = {"version": 1, "checkpoint": {"hf_id": model.hf_id, "revision": revision}}
    monkeypatch.setattr(
        benchmark_builder.subprocess, "run",
        lambda command, **_: subprocess.CompletedProcess(command, 0, json.dumps(
            {"family": "gpt2", "task": model.task, "provenance": provenance}
        ), ""),
    )
    arguments = [
        "run", "--model", "distilgpt2", "--manifest-root", str(REPO / "families"),
        "--bundle", str(bundle), "--prepare-only", "--no-build",
    ]
    if matches:
        assert main(arguments) == 0
        assert json.loads(capsys.readouterr().out)["bundles"][0]["provenance"] == provenance
        return
    with pytest.raises(SystemExit) as error:
        main(arguments)
    assert error.value.code == 2
    assert "bundle checkpoint mismatch" in capsys.readouterr().err


def test_worker_request_carries_the_manifest_bundle_identity(tmp_path: Path) -> None:
    model = ManifestCatalog(REPO / "families").resolve("distilgpt2")
    case = resolve_case(model, tmp_path / "model.bundle").with_values(runtime_root=tmp_path)
    request = case.worker_request()
    assert request["expected_family"] == model.family
    assert request["expected_task"] == model.task


def test_native_examples_depend_only_on_public_headers() -> None:
    for name in ("benchmark_worker.cpp", "dataset_benchmark.cpp"):
        source = (REPO / "apps/benchmark/native" / name).read_text(encoding="utf-8")
        assert '#include "trtmc/task.h"' in source
        assert '#include "trtmc/runtime/family_loader.h"' in source
        assert '#include "src/' not in source


def test_worker_and_catalog_resolution_have_one_explicit_path(tmp_path: Path) -> None:
    worker = tmp_path / "worker"
    worker.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    worker.chmod(0o755)
    assert find_worker(worker) == worker.resolve()

    with pytest.raises(BenchmarkError, match="use --worker"):
        find_worker()
    with pytest.raises(BenchmarkError, match="use --manifest-root"):
        default_manifest_root()

    worker_source = (REPO / "apps/benchmark/trtmc_benchmark/worker.py").read_text()
    catalog_source = (REPO / "apps/benchmark/trtmc_benchmark/catalog.py").read_text()
    assert "shutil.which" not in worker_source
    assert 'os.environ.get("TRTMC_BENCH_WORKER")' not in worker_source
    assert "TRTMC_BENCH_MANIFEST_ROOT" not in catalog_source
