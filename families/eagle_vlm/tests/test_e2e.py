# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct build, native-runtime, and official-reference E2E for eagle_vlm."""

from __future__ import annotations

from tools.e2e_evidence import evidence_stage, record_evidence
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
import pytest
import numpy as np
from tensorrt_model_connect import BuildRequest, build

FAMILY = "eagle_vlm"
TASKS = frozenset({"text_to_embedding", "text_query_documents_to_relevance"})
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST_ROOT = TEST_ROOT / "manifests"
THRESHOLD_ROOT = TEST_ROOT / "thresholds"


MANIFESTS: dict[str, dict] = {}


def _case_index() -> dict[str, tuple[Path, dict, dict]]:
    result = {}
    for path in sorted(MANIFEST_ROOT.glob("*.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        MANIFESTS[str(manifest["name"])] = manifest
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


def _cached_snapshot(manifest: dict) -> Path:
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


def _model_dir(manifest: dict) -> Path:
    explicit = os.environ.get(f"TRTMC_{FAMILY.upper()}_MODEL_DIR")
    if explicit:
        return _required_path(explicit, f"TRTMC_{FAMILY.upper()}_MODEL_DIR")
    return _cached_snapshot(manifest)


def _reference_model_dir(manifest: dict, model_dir: Path) -> Path:
    """Checkpoint the official reference runs on.

    A ModelOpt FP8 checkpoint keeps raw FP8 weights and separate scales, which
    transformers does not apply (it logs "Unknown quantization type, got modelopt"),
    so a reference loaded from it is wrong. The FP8 build is compared with the
    unquantized checkpoint of the same model, declared by the sibling manifest
    without the "-fp8" suffix.
    """
    if not manifest.get("quantization"):
        return model_dir
    base = MANIFESTS[str(manifest["name"]).removesuffix("-fp8")]
    assert not base.get("quantization") and base["task"] == manifest["task"]
    assert base["hf_id"] != manifest["hf_id"]
    return _cached_snapshot(base)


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
    record_evidence("commands", {"argv": getattr(completed, "args", None)})
    record_evidence(
        "native",
        {
            "stdout": getattr(completed, "stdout", None),
            "stderr": getattr(completed, "stderr", None),
        },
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
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))["threshold_overrides"]


def _case_text(case: dict) -> str:
    inputs = case.get("inputs") or {}
    value = str(case.get("prompt") or case.get("test_prompt") or inputs.get("prompt") or "")
    assert value, f"selected {FAMILY} E2E requires a direct prompt"
    return value


def _cosine(left, right) -> float:
    a = np.asarray(left, dtype=np.float64).reshape(-1)
    b = np.asarray(right, dtype=np.float64).reshape(-1)
    assert a.shape == b.shape and a.size > 0
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    assert denominator > 0.0
    return float(np.dot(a, b) / denominator)


def _pairwise_order(scores) -> list[int]:
    values = np.asarray(scores, dtype=np.float64)
    return [
        int(values[first] > values[second]) - int(values[first] < values[second])
        for first in range(values.size)
        for second in range(first + 1, values.size)
    ]


def _torch_dtype(precision: str):
    import torch

    return {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp32": torch.float32,
    }[precision]


def _native(
    binary: Path,
    runtime_root: Path,
    bundle: Path,
    model_dir: Path,
    manifest: dict,
    case: dict,
    tmp_path: Path,
):
    task = manifest["task"]
    if task == "text_to_embedding":
        payload = _run_json(
            binary, runtime_root, bundle, manifest, case, "embed", "--text", _case_text(case)
        )
        assert payload["pooling"] == "mean" and payload["normalization"] == "l2"
        return payload
    if task == "text_query_documents_to_relevance":
        inputs = case.get("inputs") or {}
        documents = inputs.get("documents") or [inputs.get("document") or "Paris is in France."]
        query = str(inputs.get("query") or _case_text(case))
        payload = _run_json(
            binary,
            runtime_root,
            bundle,
            manifest,
            case,
            "rerank",
            "--query",
            query,
            "--documents",
            json.dumps([str(document) for document in documents]),
        )
        assert payload["task"] == task
        assert payload["score_kind"] == "logit" and payload["order"] == "input_documents"
        scores = [float(score) for score in payload["scores"]]
        assert len(scores) == len(documents)
        # The same bundle also serves the single-pair Task through the CLI's
        # --task selector; it must rank the documents the way the list Task does.
        pair_scores = []
        for document in documents:
            pair = _run_json(
                binary,
                runtime_root,
                bundle,
                manifest,
                case,
                "rerank",
                "--task",
                "text_pair_to_relevance",
                "--query",
                query,
                "--document",
                str(document),
            )
            assert pair["task"] == "text_pair_to_relevance" and pair["score_kind"] == "logit"
            pair_scores.append(float(pair["score"]))
        assert all(math.isfinite(value) for value in pair_scores)
        assert _pairwise_order(pair_scores) == _pairwise_order(scores)
        return {"scores": scores, "pair_scores": pair_scores}
    raise AssertionError(f"{FAMILY} has no direct native test for task={task}")


def _official_reference(model_dir: Path, manifest: dict, case: dict, tmp_path: Path):
    task = manifest["task"]
    import torch
    from transformers import (
        AutoModel,
        AutoModelForSequenceClassification,
        AutoProcessor,
        AutoTokenizer,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if task == "text_query_documents_to_relevance":
        inputs = case.get("inputs") or {}
        documents = inputs.get("documents") or [inputs.get("document") or "Paris is in France."]
        query = str(inputs.get("query") or _case_text(case))
        processor = AutoProcessor.from_pretrained(
            model_dir,
            trust_remote_code=True,
            max_input_tiles=6,
            use_thumbnail=True,
            rerank_max_length=8192,
        )
        encoded = processor.process_queries_documents_crossencoder(
            [
                {"question": query, "doc_text": str(document), "doc_image": ""}
                for document in documents
            ]
        )
        model = (
            AutoModelForSequenceClassification.from_pretrained(
                model_dir,
                trust_remote_code=True,
                torch_dtype=_torch_dtype(case["reference_precision"]),
            )
            .to(device)
            .eval()
        )
        encoded = {
            key: value.to(device) if hasattr(value, "to") else value
            for key, value in encoded.items()
        }
        with torch.no_grad():
            logits = model(**encoded).logits.float().cpu().reshape(-1)
        if logits.numel() == len(documents):
            scores = logits
        else:
            scores = logits.reshape(len(documents), -1)[:, -1]
        return {"scores": scores.tolist()}
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    encoded = tokenizer(_case_text(case), return_tensors="pt", truncation=True)
    model = (
        AutoModel.from_pretrained(
            model_dir, trust_remote_code=True, torch_dtype=_torch_dtype(case["reference_precision"])
        )
        .to(device)
        .eval()
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with torch.no_grad():
        outputs = model(**encoded, output_hidden_states=True)
    hidden = outputs.hidden_states[-1]
    mask = encoded["attention_mask"].unsqueeze(-1).float()
    values = (hidden * mask).sum(1)[0] / mask.sum(1)[0].clamp(min=1e-09)
    values = torch.nn.functional.normalize(values, p=2, dim=0)
    return {"values": values.float().cpu().numpy()}


def test_fp8_reference_uses_the_unquantized_checkpoint(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(sys.modules[__name__], "_cached_snapshot", lambda m: Path(m["hf_id"]))
    for name in ("nemotron-embed-vl-1b-v2", "nemotron-rerank-vl-1b-v2"):
        quantized = MANIFESTS[f"{name}-fp8"]
        base = MANIFESTS[name]
        assert quantized["quantization"] == "fp8"
        assert _reference_model_dir(quantized, tmp_path / "fp8") == Path(base["hf_id"])
        assert _reference_model_dir(base, tmp_path / "base") == tmp_path / "base"


def test_embedding_reference_requests_hidden_states(monkeypatch, tmp_path: Path) -> None:
    import torch
    import transformers

    class Tokenizer:
        def __call__(self, *args, **kwargs):
            del args, kwargs
            return {
                "input_ids": torch.tensor([[1, 2]]),
                "attention_mask": torch.tensor([[1, 1]]),
            }

    class Model:
        def to(self, device):
            del device
            return self

        def eval(self):
            return self

        def __call__(self, **kwargs):
            assert kwargs.pop("output_hidden_states") is True
            device = kwargs["input_ids"].device
            return type(
                "Output",
                (),
                {
                    "hidden_states": (
                        torch.zeros(1, 2, 2, device=device),
                        torch.tensor([[[3.0, 4.0]] * 2], device=device),
                    )
                },
            )()

    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        lambda *args, **kwargs: Tokenizer(),
    )
    monkeypatch.setattr(
        transformers.AutoModel,
        "from_pretrained",
        lambda *args, **kwargs: Model(),
    )
    result = _official_reference(
        tmp_path,
        {"task": "text_to_embedding"},
        {"prompt": "test", "reference_precision": "fp32"},
        tmp_path,
    )
    np.testing.assert_allclose(result["values"], [0.6, 0.8], rtol=0.0, atol=1e-6)


def test_reranking_reference_uses_checkpoint_processor(monkeypatch, tmp_path: Path) -> None:
    import torch
    import transformers

    class Processor:
        def process_queries_documents_crossencoder(self, examples):
            assert examples == [
                {"question": "query", "doc_text": "first", "doc_image": ""},
                {"question": "query", "doc_text": "second", "doc_image": ""},
            ]
            return {
                "input_ids": torch.tensor([[1, 2], [3, 4]]),
                "attention_mask": torch.ones(2, 2, dtype=torch.int64),
                "metadata": "kept",
            }

    class Model:
        def to(self, device):
            del device
            return self

        def eval(self):
            return self

        def __call__(self, **kwargs):
            assert kwargs["input_ids"].shape == (2, 2)
            assert kwargs["metadata"] == "kept"
            return type("Output", (), {"logits": torch.tensor([[1.0], [2.0]])})()

    monkeypatch.setattr(
        transformers.AutoProcessor,
        "from_pretrained",
        lambda *args, **kwargs: Processor(),
    )
    monkeypatch.setattr(
        transformers.AutoModelForSequenceClassification,
        "from_pretrained",
        lambda *args, **kwargs: Model(),
    )
    result = _official_reference(
        tmp_path,
        {"task": "text_query_documents_to_relevance"},
        {
            "inputs": {"prompt": "query", "documents": ["first", "second"]},
            "reference_precision": "fp32",
        },
        tmp_path,
    )
    assert result == {"scores": [1.0, 2.0]}


def test_reranking_bundle_uses_checkpoint_pooling(monkeypatch, tmp_path: Path) -> None:
    from types import SimpleNamespace

    from families.eagle_vlm import model as family_model

    config = SimpleNamespace(
        model_type="llama_nemotron_vl_rerank", vocab_size=100, raw={"pooling": "avg"}
    )
    model = SimpleNamespace(
        load_weights=lambda *args, **kwargs: {},
        build_engine=lambda *args, **kwargs: b"engine",
    )
    sections = {}
    monkeypatch.setattr(family_model.ModelConfig, "from_dir", lambda model_dir: config)
    monkeypatch.setattr(family_model, "_EagleModel", lambda: model)
    monkeypatch.setattr(family_model, "_tokenizer_runtime_contract", lambda model_dir: {})
    family_model.build(
        SimpleNamespace(
            model_dir=tmp_path,
            backend="trt",
            dynamic_kv_cache=False,
            mtp_seq_len=None,
            max_prefill_tokens=None,
            image_height=None,
            image_width=None,
            video_num_frames=None,
            max_batch_size=1,
            context_parallel_size=1,
            task="text_query_documents_to_relevance",
            quantization=None,
            fp32_layers=(),
            tensor_parallel_size=1,
            max_sequence_length=685,
            precision="fp16",
            verbose=False,
        ),
        SimpleNamespace(
            set_header=lambda **kwargs: None,
            add_bytes=lambda *args: None,
            add_json=lambda name, data: sections.update({name: data}),
        ),
    )
    assert sections["runtime.json"] == {
        "tensor_parallel_size": 1,
        "vocab_size": 100,
        "pooling": "avg",
    }


def _assert_parity(actual, expected, manifest: dict, case: dict, thresholds: dict) -> None:
    task = manifest["task"]
    if task in {"text_to_pooled_features", "text_to_embedding"}:
        actual_values = np.asarray(actual["values"]).reshape(-1)
        expected_values = np.asarray(expected["values"]).reshape(-1)
        configured = thresholds.get(
            "contract_cosine_threshold", thresholds.get("cls_embedding_cosine", 0.98)
        )
        assert _cosine(actual_values, expected_values) >= max(float(configured), 0.8)
        return
    if task == "text_query_documents_to_relevance":
        left = np.asarray(actual["scores"], dtype=np.float64)
        right = np.asarray(expected["scores"], dtype=np.float64)
        assert left.shape == right.shape and left.size >= 2
        pairwise = []
        for first in range(left.size):
            for second in range(first + 1, left.size):
                left_order = int(left[first] > left[second]) - int(left[first] < left[second])
                right_order = int(right[first] > right[second]) - int(right[first] < right[second])
                pairwise.append(left_order == right_order)
        agreement = float(np.mean(pairwise))
        assert agreement >= float(thresholds.get("contract_ranking_agreement", 0.9))
        if "contract_score_max_abs_diff" in thresholds:
            assert np.max(np.abs(left - right)) <= float(thresholds["contract_score_max_abs_diff"])
        return
    raise AssertionError(f"{FAMILY} has no parity gate for task={task}")


def test_reranking_gate_distinguishes_ties_from_strict_order() -> None:
    manifest = {"task": "text_query_documents_to_relevance"}
    thresholds = {"contract_ranking_agreement": 1.0}
    _assert_parity({"scores": [1.0, 1.0]}, {"scores": [2.0, 2.0]}, manifest, {}, thresholds)
    with pytest.raises(AssertionError):
        _assert_parity({"scores": [1.0, 1.0]}, {"scores": [1.0, 2.0]}, manifest, {}, thresholds)


def test_reranking_gate_checks_score_distance_when_configured() -> None:
    manifest = {"task": "text_query_documents_to_relevance"}
    thresholds = {"contract_ranking_agreement": 1.0, "contract_score_max_abs_diff": 0.5}
    _assert_parity({"scores": [-8.9, -10.1]}, {"scores": [-9.0, -10.3]}, manifest, {}, thresholds)
    with pytest.raises(AssertionError):
        _assert_parity(
            {"scores": [-8.9, -10.1]}, {"scores": [-0.3, -0.5]}, manifest, {}, thresholds
        )


def _assert_sdk_consumers(
    runtime_root: Path, bundle: Path, manifest: dict, case: dict, expected: dict
) -> None:
    native_build = _required_path(os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR")
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(
        value for value in (str(runtime_root), env.get("LD_LIBRARY_PATH", "")) if value
    )
    task = manifest["task"]
    if task == "text_to_embedding":
        inputs = [_case_text(case)]
    else:
        case_inputs = case.get("inputs") or {}
        documents = case_inputs.get("documents") or [
            case_inputs.get("document") or "Paris is in France."
        ]
        inputs = [str(case_inputs.get("query") or _case_text(case)), *map(str, documents)]
    outputs = []
    for language in ("c", "cpp"):
        consumer = native_build / f"test_eagle_vlm_sdk_{language}"
        assert consumer.is_file(), f"build the family-owned SDK consumer: {consumer.name}"
        completed = subprocess.run(
            [str(consumer), str(bundle), str(runtime_root), task, *inputs],
            check=True,
            capture_output=True,
            text=True,
            env=env,
            timeout=600,
        )
        payloads = [line for line in completed.stdout.splitlines() if line.startswith("{")]
        assert len(payloads) == 1, f"SDK {language} consumer must return one result"
        actual = json.loads(payloads[0])
        record_evidence(f"sdk_{language}", actual)
        assert actual["task"] == task
        if task == "text_to_embedding":
            assert actual["pooling"] == "mean" and actual["normalization"] == "l2"
            assert actual["dim"] == len(actual["values"]) == len(expected["values"])
            assert all(math.isfinite(value) for value in actual["values"])
        else:
            assert actual["score_kind"] == "logit"
            assert len(actual["scores"]) == len(expected["scores"])
            assert all(math.isfinite(value) for value in actual["scores"])
        outputs.append(actual)
    assert outputs[0] == outputs[1]


def test_official_checkpoint_e2e(case_name: str, tmp_path: Path) -> None:
    _, manifest, case = CASES[case_name]
    record_evidence("inputs", {"manifest": manifest, "case": CASES[case_name][-1]})
    model_dir = _model_dir(manifest)
    record_evidence(
        "checkpoint",
        {
            "model_dir": str(model_dir),
            "hf_id": manifest.get("hf_id"),
            "hf_revision": manifest.get("hf_revision"),
        },
    )
    binary, runtime_root = _runtime(manifest)
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        _build(model_dir, bundle, manifest)
    with evidence_stage("native"):
        actual = _native(binary, runtime_root, bundle, model_dir, manifest, case, tmp_path)
    record_evidence("native", actual)
    if int(manifest["tensor_parallel_size"]) == 1:
        # The single-process SDK consumers cannot join the multi-process mpirun
        # launch the tensor-parallel manifests need.
        with evidence_stage("sdk"):
            _assert_sdk_consumers(runtime_root, bundle, manifest, case, actual)
    with evidence_stage("reference"):
        expected = _official_reference(
            _reference_model_dir(manifest, model_dir), manifest, case, tmp_path
        )
    record_evidence("reference", expected)
    with evidence_stage("compare"):
        _assert_parity(
            actual, expected, manifest, case, record_evidence("thresholds", _thresholds(case_name))
        )
