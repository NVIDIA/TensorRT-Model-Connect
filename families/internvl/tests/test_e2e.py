# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct build, native-runtime, and declared-reference E2E for internvl."""

from __future__ import annotations

from tools.e2e_evidence import evidence_stage, record_evidence
import json
import os
import re
import shutil
import string
import struct
import tempfile
import subprocess
from pathlib import Path
import numpy as np
import pytest
from tensorrt_model_connect import BuildRequest, build

FAMILY = "internvl"
TASKS = frozenset({"images_text_to_text"})
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST_ROOT = TEST_ROOT / "manifests"
THRESHOLD_ROOT = TEST_ROOT / "thresholds"


def _case_index() -> dict[str, tuple[Path, dict, dict]]:
    result = {}
    for path in sorted(MANIFEST_ROOT.glob("*.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert manifest["family"] == FAMILY
        assert manifest["task"] in TASKS
        assert manifest["compatible_bundle_tasks"] == ["vision_language_generation"], path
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


def _runtime(manifest: dict) -> tuple[Path, Path, dict[str, Path]]:
    runtime_root = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT").resolve()
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR") or runtime_root).resolve()
    configured = (native_build / "CMakeCache.txt").is_file() and os.access(native_build, os.W_OK)

    def locate(name: str) -> Path:
        if configured:
            return native_build / name
        for root in (runtime_root, native_build):
            candidate = root / name
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return candidate
        return runtime_root / name

    clients = {language: locate(f"test_internvl_sdk_{language}") for language in ("c", "cpp")}
    targets = [client.name for client in clients.values()]
    if explicit := os.environ.get("TRTMC_BINARY"):
        path = Path(explicit)
        if not path.is_file() and "/" not in explicit:
            path = Path(shutil.which(explicit) or explicit)
        binary = path.resolve()
        assert binary.is_file() and os.access(binary, os.X_OK), f"missing executable: {binary}"
    elif native_build != runtime_root and (runtime_root / "trtmc").is_file():
        binary = runtime_root / "trtmc"
    else:
        binary = locate("trtmc")
        targets.append("trtmc")
    if configured:
        subprocess.run(["cmake", "--build", str(native_build), "--target", *targets], check=True, timeout=1800)
    for executable in (binary, *clients.values()):
        assert executable.is_file() and os.access(executable, os.X_OK), f"missing executable: {executable}"
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file()
    assert (runtime_root / f"libtrtmc_model_{FAMILY}.so").is_file()
    import torch

    required_gpus = int(manifest["tensor_parallel_size"])
    assert torch.cuda.is_available(), f"selected {FAMILY} E2E requires CUDA"
    assert torch.cuda.device_count() >= required_gpus, (
        f"selected {FAMILY} E2E requires {required_gpus} GPUs, found {torch.cuda.device_count()}"
    )
    return binary, runtime_root, clients


def _sdk_command(language: str, binary: Path, bundle: Path, runtime_root: Path,
                 fixture: dict, fixture_path: Path) -> list[str]:
    if language == "cpp":
        fixture_path.write_text(json.dumps(fixture), encoding="utf-8")
        return [str(binary), str(bundle), str(runtime_root), str(fixture_path)]
    prefix = np.asarray(fixture.get("source_ids", []), dtype=np.int32)
    ids = np.asarray(fixture["token_ids"], dtype=np.int32)
    prompt, text = fixture["prompt"].encode(), fixture["text"].encode()
    data = fixture_path.with_suffix(".bin")
    data.write_bytes(struct.pack("=5I", len(prefix), len(ids), len(prompt), len(text), fixture["max_new_tokens"])
                     + prefix.tobytes() + ids.tobytes() + prompt + text)
    command = [str(binary), str(bundle), str(runtime_root), str(data)]
    if "image" in fixture:
        command.append(fixture["image"])
    return command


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


def _run_process(invocation, runtime_root, bundle, manifest, case):
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(runtime_root), env.get("LD_LIBRARY_PATH"))))
    with tempfile.TemporaryDirectory(dir=bundle.parent, prefix="internvl-ranks-") as directory:
        ranks = int(manifest["tensor_parallel_size"])
        if ranks > 1:
            mpirun = shutil.which("mpirun")
            assert mpirun, "selected multi-GPU E2E requires mpirun"
            env["TRTMC_NCCL_RENDEZVOUS"] = str(Path(directory) / "group.id")
            prefix = [mpirun, "--tag-output", "-np", str(ranks)]
            for name in ("LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "TRTMC_NCCL_RENDEZVOUS"):
                if name in env:
                    prefix.extend(["-x", name])
            invocation = [*prefix, *invocation]
        return subprocess.run(invocation, check=True, capture_output=True, text=True, env=env,
                              timeout=int(case.get("runtime_timeout_s", 3600)))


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
    completed = _run_process(invocation, runtime_root, bundle, manifest, case)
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


def _thresholds(case_name: str) -> dict:
    path = THRESHOLD_ROOT / f"{case_name}.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))["threshold_overrides"]


def _asset(raw: str, *, report_role: str = "inputs") -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = TEST_ROOT / path
    assert path.is_file(), f"selected {FAMILY} E2E asset does not exist: {path}"
    record_evidence(report_role, {str(raw): path})
    return path


def _case_text(case: dict) -> str:
    inputs = case.get("inputs") or {}
    value = str(case.get("prompt") or case.get("test_prompt") or inputs.get("prompt") or "")
    assert value, f"selected {FAMILY} E2E requires a direct prompt"
    return value


def _official_prompt(processor, user_prompt: str) -> str:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": user_prompt},
            ],
        }
    ]
    prompt = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    assert isinstance(prompt, str) and user_prompt in prompt and "<IMG_CONTEXT>" in prompt
    return prompt


def _edit_distance(left: str, right: str) -> float:
    a = " ".join(left.lower().split())
    b = " ".join(right.lower().split())
    previous = list(range(len(b) + 1))
    for index, char_a in enumerate(a, start=1):
        current = [index]
        for offset, char_b in enumerate(b, start=1):
            current.append(
                min(
                    current[-1] + 1, previous[offset] + 1, previous[offset - 1] + (char_a != char_b)
                )
            )
        previous = current
    return previous[-1] / max(len(a), len(b), 1)


def _canonical_vl_answers(left: str, right: str) -> tuple[str, str]:
    def normalize(value: str) -> str:
        return " ".join(value.casefold().split()).strip(string.punctuation + string.whitespace)

    left = normalize(left)
    right = normalize(right)
    left_words = re.findall(r"\b\w+\b", left)
    right_words = re.findall(r"\b\w+\b", right)
    if len(left_words) == 1 and len(right_words) > 1 and left_words[0] in right_words:
        return left_words[0], left_words[0]
    if len(right_words) == 1 and len(left_words) > 1 and right_words[0] in left_words:
        return right_words[0], right_words[0]
    return left, right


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
    manifest["task"]
    image = _asset(case["test_image"])
    return _run_json(
        binary,
        runtime_root,
        bundle,
        manifest,
        case,
        "run",
        "--prompt",
        _case_text(case),
        "--image",
        str(image),
        "--max-new-tokens",
        str(int(case["max_new_tokens"])),
        "--temperature",
        "1",
        "--top-k",
        "1",
    )


def _official_reference(model_dir: Path, manifest: dict, case: dict, tmp_path: Path):
    manifest["task"]
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    device = case.get("reference_device", "cuda")
    image = Image.open(_asset(case["test_image"])).convert("RGB")
    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
    model = (
        AutoModelForImageTextToText.from_pretrained(
            model_dir, trust_remote_code=True, torch_dtype=_torch_dtype(case["reference_precision"])
        )
        .to(device)
        .eval()
    )
    encoded = processor(
        text=_official_prompt(processor, _case_text(case)),
        images=image,
        return_tensors="pt",
    )
    encoded = {
        key: value.to(device) if hasattr(value, "to") else value for key, value in encoded.items()
    }
    with torch.no_grad():
        generated = model.generate(
            **encoded, max_new_tokens=int(case["max_new_tokens"]), do_sample=False
        )
    input_length = encoded.get("input_ids", torch.empty(1, 0)).shape[-1]
    ids = generated[0]
    if ids.numel() > input_length:
        ids = ids[input_length:]
    result = {"token_ids": ids.cpu().tolist(), "text": processor.decode(ids, skip_special_tokens=True)}
    if case["name"] == "internvl3-2b":
        raw_prompt = "The capital of France is"
        raw = processor.tokenizer(raw_prompt, add_special_tokens=False, return_tensors="pt").to(device)
        with torch.no_grad():
            sequence = model.generate(**raw, max_new_tokens=4, do_sample=False)[0, raw.input_ids.shape[1]:]
        result["raw_continuation"] = {"prompt": raw_prompt, "max_new_tokens": 4,
                                      "source_ids": raw.input_ids[0].tolist(), "token_ids": sequence.tolist(),
                                      "text": processor.decode(sequence, skip_special_tokens=True)}
    return result


def _golden_reference(case: dict) -> dict:
    metadata = case.get("metadata")
    assert isinstance(metadata, dict), f"{case['name']} golden reference requires metadata"
    value = metadata.get("golden_snapshot_path")
    assert isinstance(value, str) and value, (
        f"{case['name']} golden reference requires metadata.golden_snapshot_path"
    )
    path = _asset(value, report_role="reference_assets")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(payload, dict), f"{case['name']} golden reference must be an object: {path}"
    assert isinstance(payload.get("text"), str) and payload["text"].strip(), (
        f"{case['name']} golden reference requires non-empty text: {path}"
    )
    return payload


def _reference(model_dir: Path, manifest: dict, case: dict, tmp_path: Path):
    backend = case.get("reference_backend")
    if backend == "golden_snapshot":
        return _golden_reference(case)
    if backend == "hf_transformers":
        return _official_reference(model_dir, manifest, case, tmp_path)
    raise AssertionError(f"unsupported {FAMILY} reference backend: {backend!r}")


def _assert_parity(actual, expected, manifest: dict, case: dict, thresholds: dict) -> None:
    del manifest
    actual_text = str(actual["text"])
    expected_text = str(expected["text"])
    if str(case["name"]).startswith("internvl3-8b"):
        assert actual_text
        canonical_actual, canonical_expected = _canonical_vl_answers(actual_text, expected_text)
        assert _edit_distance(canonical_actual, canonical_expected) <= float(
            thresholds.get("contract_ned_threshold", 0.15)
        )
        return

    distance = _edit_distance(actual_text, expected_text) if expected_text else 0.0
    ned_ok = distance <= float(thresholds["normalized_text_edit_distance"])
    actual_words = actual_text.casefold().split()
    expected_words = expected_text.casefold().split()
    token_ok = True
    if actual_words and expected_words:
        count = min(len(actual_words), len(expected_words))
        matches = sum(
            left == right for left, right in zip(actual_words[:count], expected_words[:count])
        )
        token_ok = matches / count >= float(thresholds["token_agreement_rate"])
    assert actual_text.strip()
    assert ned_ok or token_ok


def _assert_native_vision_health(features) -> None:
    values = np.asarray(features)
    assert values.size > 0
    assert np.isfinite(values).all()
    assert np.any(values != 0)


def test_native_vision_health_rejects_invalid_output() -> None:
    _assert_native_vision_health(np.asarray([1.0], dtype=np.float32))
    for invalid in ([], [0.0], [np.nan]):
        with pytest.raises(AssertionError):
            _assert_native_vision_health(invalid)


def test_canonical_vl_contract_aligns_an_embedded_single_word_answer() -> None:
    assert _canonical_vl_answers("Paris.", "The answer is Paris") == ("paris", "paris")


def test_2b_comparator_accepts_ned_or_word_agreement() -> None:
    manifest = {"task": "vision_language_generation"}
    case = {"name": "internvl3-2b"}
    _assert_parity(
        {"text": "Paris extra"},
        {"text": "Paris"},
        manifest,
        case,
        {"normalized_text_edit_distance": 0.0, "token_agreement_rate": 1.0},
    )
    _assert_parity(
        {"text": "Paris!"},
        {"text": "Paris"},
        manifest,
        case,
        {"normalized_text_edit_distance": 0.2, "token_agreement_rate": 1.0},
    )
    with pytest.raises(AssertionError):
        _assert_parity(
            {"text": "London"},
            {"text": "Paris"},
            manifest,
            case,
            {"normalized_text_edit_distance": 0.2, "token_agreement_rate": 0.5},
        )


def test_reference_routes_keep_8b_on_golden_and_2b_on_hf() -> None:
    expected_backends = {
        "internvl3-2b": "hf_transformers",
        "internvl3-2b-fp8": "hf_transformers",
        "internvl3-2b-tp2": "hf_transformers",
        "internvl3-8b": "golden_snapshot",
        "internvl3-8b-tp4": "golden_snapshot",
    }
    assert {name: case["reference_backend"] for name, (_, _, case) in CASES.items()} == (
        expected_backends
    )
    for name in ("internvl3-8b", "internvl3-8b-tp4"):
        _, manifest, case = CASES[name]
        reference = _reference(Path("unused"), manifest, case, Path("unused"))
        assert reference == {"text": "White"}
        assert "vision_features" not in reference
        _assert_parity(
            {"text": "White"},
            reference,
            manifest,
            case,
            _thresholds(name),
        )


def test_golden_reference_fails_closed_for_missing_or_invalid_data(tmp_path: Path) -> None:
    case = {
        "name": "broken-golden",
        "metadata": {"golden_snapshot_path": str(tmp_path / "missing.json")},
    }
    with pytest.raises(AssertionError, match="does not exist"):
        _golden_reference(case)

    invalid = tmp_path / "invalid.json"
    invalid.write_text("not JSON", encoding="utf-8")
    case["metadata"]["golden_snapshot_path"] = str(invalid)
    with pytest.raises(json.JSONDecodeError):
        _golden_reference(case)

    invalid.write_text("{}", encoding="utf-8")
    with pytest.raises(AssertionError, match="requires non-empty text"):
        _golden_reference(case)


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
    binary, runtime_root, sdk = _runtime(manifest)
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        _build(model_dir, bundle, manifest)
        info = json.loads(subprocess.check_output([str(binary), "inspect", str(bundle)], text=True))
        assert info["family"] == FAMILY and info["task"] == manifest["task"]
        record_evidence("bundle_task", info["task"])
    with evidence_stage("native"):
        from families.internvl.tests.vision_oracle import native_vision_features

        vision_features = native_vision_features(bundle, _asset(case["test_image"]))
        record_evidence("native_vision_features", vision_features)
    with evidence_stage("compare"):
        _assert_native_vision_health(vision_features)
    with evidence_stage("native"):
        actual = _native(binary, runtime_root, bundle, model_dir, manifest, case, tmp_path)
    record_evidence("native", actual)
    with evidence_stage("reference"):
        expected = _reference(model_dir, manifest, case, tmp_path)
    record_evidence("reference", expected)
    with evidence_stage("compare"):
        _assert_parity(
            actual, expected, manifest, case, record_evidence("thresholds", _thresholds(case_name))
        )
    with evidence_stage("public_sdk"):
        fixtures = [{"prompt": _case_text(case), "image": str(_asset(case["test_image"])),
                     "token_ids": actual["token_ids"], "text": actual["text"], "max_new_tokens": int(case["max_new_tokens"])}]
        if "raw_continuation" in expected:
            fixtures.append(expected["raw_continuation"])
        receipts = []
        for index, fixture in enumerate(fixtures):
            fixture_file = tmp_path / f"sdk-{index}.json"
            for language in ("c", "cpp"):
                completed = _run_process(_sdk_command(language, sdk[language], bundle, runtime_root, fixture, fixture_file),
                                         runtime_root, bundle, manifest, case)
                receipts.append({"language": language, "kind": "image" if "image" in fixture else "raw",
                                 "text": fixture["text"], "token_ids": fixture["token_ids"], "argv": completed.args})
        record_evidence("public_clients", receipts)
