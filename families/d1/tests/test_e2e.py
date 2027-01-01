# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""d1 checkpoint -> bundle -> native structured_decision Task -> option probabilities.

The reference is upstream ``transformers.Lfm2VlForConditionalGeneration`` + ``Lfm2VlProcessor``
(``trust_remote_code=False``, ``use_safetensors=True``) in BF16 on CUDA. Every question's option
probabilities, answer values, option log-probability mass, top option, and full-record token usage
are compared against the native TensorRT runtime.
"""

import json
import os
from pathlib import Path
import re
import subprocess

import pytest

from families.d1.tests.media import stage_record
from tools.e2e_evidence import evidence_stage, record_evidence

_FAMILY = "d1"
_TEST_DIR = Path(__file__).parent
# Test tolerances for option probabilities / answer values and option log-probability mass against
# the release's BF16 pass across the 5 E2E cases in tests/manifests/d1-3b.json.
PROBABILITY_TOLERANCE = 0.05
LOG_MASS_TOLERANCE = 0.02
# The FP8 build (tests/manifests/d1-3b-fp8.json) against the same BF16 reference. The largest
# measured option probability error is 0.078 (B200) to 0.095 (B300), on the six-option `worst`
# question of long-state; every other question stays within 0.003. Activation scales x0.3 give
# 0.52 there and another top option (README "FP8 quantization").
FP8_PROBABILITY_TOLERANCE = 0.2
FP8_LOG_MASS_TOLERANCE = 0.02


def _load_cases(directory: Path) -> dict:
    cases = {}
    for path in sorted(directory.glob("*.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert manifest["family"] == _FAMILY and manifest["precision"] == "bf16", path
        assert manifest.get("quantization", "none") in ("none", "fp8"), path
        assert manifest["tensor_parallel_size"] == 1, path
        for case in manifest["testcases"]:
            assert case["name"] not in cases, case["name"]
            assert (_TEST_DIR / case["inputs"]["document_path"]).is_file(), case["name"]
            cases[case["name"]] = (manifest, case)
    assert cases, f"{_FAMILY} has no E2E cases"
    return cases


_CASES = _load_cases(_TEST_DIR / "manifests")


def _csv_values(values) -> set[str]:
    return {item.strip() for value in values for item in str(value).split(",") if item.strip()}


def _selection(config) -> tuple[set[str], set[str]]:
    """Names selected by --e2e-model or --e2e-models-file, and testcases selected by --e2e-testcase."""
    models = _csv_values(config.getoption("--e2e-model", default=[]) or [])
    models_file = config.getoption("--e2e-models-file", default=None)
    if models_file:
        path = Path(models_file)
        assert path.is_file(), f"E2E models file does not exist: {path}"
        models |= {
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
    return models, _csv_values(config.getoption("--e2e-testcase", default=[]) or [])


def _collected_cases(items) -> set[str]:
    """The `case_name` parameters of every `test_*e2e` item collected in this session."""
    cases = set()
    for item in items:
        parameters = getattr(getattr(item, "callspec", None), "params", {})
        if re.fullmatch(r"test_.*e2e", getattr(item, "originalname", "") or "") and "case_name" in parameters:
            cases.add(str(parameters["case_name"]))
    return cases


def _selected_cases(models: set[str], testcases: set[str], collected: set[str]) -> set[str]:
    """The d1 cases an explicit E2E selection names (the intersection of its filters).

    A testcase list that names none of the cases the model filter selects, or (without a model
    filter) none of the cases collected in this session, is a wrong selection and must not pass
    empty."""
    if testcases and not models and not (testcases & collected):
        pytest.fail(f"--e2e-testcase {sorted(testcases)} matches no E2E case collected in this session")
    cases = {name for name, (manifest, _) in _CASES.items()
             if not models or {_FAMILY, manifest["name"], name} & models}
    if testcases and models and cases and not (cases & testcases):
        pytest.fail(f"--e2e-testcase {sorted(testcases)} matches none of the selected {_FAMILY} cases")
    if testcases and not models:
        return cases & testcases & collected
    return cases & testcases if testcases else cases


def _require_selected(case_name: str, config, collected: set[str]) -> None:
    models, testcases = _selection(config)
    if os.environ.get("TRTMC_E2E") != "1" and not (models or testcases):
        pytest.skip("real family E2E requires TRTMC_E2E=1 or an explicit E2E selection")
    if case_name not in _selected_cases(models, testcases, collected):
        pytest.skip(f"{case_name} was not selected")


def _runtime_root() -> Path:
    runtime_root = Path(os.environ.get("TRTMC_RUNTIME_ROOT", ""))
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file(), "selected E2E requires TRTMC_RUNTIME_ROOT"
    assert (runtime_root / f"libtrtmc_model_{_FAMILY}.so").is_file(), "TRTMC_RUNTIME_ROOT lacks the d1 runtime"
    return runtime_root


def _checkpoint(manifest: dict) -> Path:
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    # The pre-merge runs offline with a cache that holds only the pinned snapshot.
    try:
        return Path(snapshot_download(manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True))
    except LocalEntryNotFoundError as error:
        raise AssertionError(f"{manifest['hf_id']} at {manifest['hf_revision']} is not in the cache") from error


@pytest.fixture(scope="module")
def _bundles(tmp_path_factory):
    built = {}

    def resolve(manifest: dict) -> tuple[Path, Path]:
        if manifest["name"] not in built:
            checkpoint = _checkpoint(manifest)
            from families.d1.cli import build

            bundle = tmp_path_factory.mktemp(manifest["name"]) / manifest["bundle"]
            build(model=str(checkpoint), output=bundle, max_sequence_length=manifest["max_sequence_length"],
                  quantization=manifest.get("quantization", "none"))
            assert bundle.is_file(), bundle
            built[manifest["name"]] = (checkpoint, bundle)
        return built[manifest["name"]]

    return resolve


@pytest.fixture(scope="module")
def _reference():
    loaded = {}

    def resolve(checkpoint: Path):
        import torch

        from families.d1.tests.reference import load_model

        if checkpoint not in loaded:
            loaded.clear()
            torch.cuda.empty_cache()
            loaded[checkpoint] = load_model(checkpoint, torch.bfloat16)
        return loaded[checkpoint]

    yield resolve
    loaded.clear()


def _option_ids(question: dict) -> list[str]:
    kind = question.get("type", "choice")
    if kind == "noul":
        return ["yes", "no"]
    if kind == "score":
        return [str(i) for i in range(len(question["criteria"]))]
    return list(question["criteria"])


def _answer_difference(native: dict, reference: dict, question: dict) -> tuple[float, bool]:
    """Largest difference of an answer's values from system_one's, and whether every non-numeric
    field (keys, type, choice, legend, option names) agrees. A score's expected level is divided by
    its largest level, so every value is compared on the probability scale."""
    same = (set(native) == set(reference) and native["type"] == reference["type"]
            and native.get("choice") == reference.get("choice") and native.get("legend") == reference.get("legend")
            and list(native.get("probabilities", {})) == list(reference.get("probabilities", {})))
    errors = [abs(native[key] - reference[key]) for key in ("noul", "confidence") if key in native and key in reference]
    if "score" in native and "score" in reference:
        errors.append(abs(native["score"] - reference["score"]) / (len(question["criteria"]) - 1))
    errors += [abs(native["probabilities"][key] - reference["probabilities"][key])
               for key in native.get("probabilities", {}) if key in reference.get("probabilities", {})]
    return max(errors, default=0.0), same


def _log_mass(log_probabilities) -> float:
    """log(sum(exp(values))) in float64."""
    import numpy as np

    values = np.asarray(log_probabilities, dtype=np.float64)
    top = float(values.max())
    return top + float(np.log(np.exp(values - top).sum()))


def _answer_matches_scores(answer: dict, score: dict) -> bool:
    """The answer is the release's formula applied to the returned option probabilities."""
    probabilities = score["probabilities"]
    best = max(range(len(probabilities)), key=probabilities.__getitem__)
    close = lambda a, b: abs(a - b) <= 1e-6  # noqa: E731
    if answer["type"] == "noul":
        return close(answer["noul"], probabilities[0])
    values = list(answer["probabilities"].values())
    if list(answer["probabilities"]) != score["option_ids"] or not all(map(close, values, probabilities)):
        return False
    if answer["type"] == "choice":
        return answer["choice"] == score["option_ids"][best] and close(answer["confidence"], probabilities[best])
    expected = sum(i * p for i, p in enumerate(probabilities))
    return close(answer["score"], expected) and close(answer["confidence"], probabilities[best])


@pytest.mark.parametrize("case_name", sorted(_CASES))
def test_e2e(case_name: str, request, tmp_path: Path, _bundles, _reference) -> None:
    manifest, case = _CASES[case_name]
    _require_selected(case_name, request.config, _collected_cases(request.session.items))
    import numpy as np
    import torch

    from families.d1.tests.reference import decide

    assert torch.cuda.is_available(), "selected E2E requires CUDA"
    runtime_root = _runtime_root()
    probe = request.getfixturevalue("d1_task_probe")
    staged = stage_record(_TEST_DIR / case["inputs"]["document_path"], tmp_path / "record")
    record = json.loads(staged.read_text(encoding="utf-8"))
    inputs = {"prompt": json.dumps({"state": record["state"], "questions": record["questions"]},
                                   ensure_ascii=False, indent=2)}
    for index, name in enumerate(record.get("images", [])):
        inputs["image" if index == 0 else f"image_{index}"] = staged.parent / name
    record_evidence("inputs", inputs)
    checkpoint, bundle = _bundles(manifest)
    record_evidence("checkpoint", {"hf_id": manifest["hf_id"], "hf_revision": manifest["hf_revision"]})

    with evidence_stage("native"):
        completed = subprocess.run([str(probe), str(bundle), str(runtime_root), str(staged), "2"],
                                   capture_output=True, text=True)
        assert completed.returncode == 0, completed.stderr or completed.stdout
        native = json.loads(completed.stdout)
    assert not [name for name in native["loaded_libraries"]
                if any(word in name.lower() for word in ("python", "torch", "c10"))]
    first, second = native["results"]
    assert first["scores"] == second["scores"], "repeated native calls must give identical scores"
    assert first["response"] == second["response"], "repeated native calls must give identical responses"
    assert first["input_tokens"] == second["input_tokens"], "repeated native calls must report identical input_tokens"
    with evidence_stage("reference"):
        reference = decide(_reference(checkpoint), staged)

    native_probabilities = {s["question_id"]: s["probabilities"] for s in first["scores"]}
    native_log_probabilities = {s["question_id"]: s["logits"] for s in first["scores"]}
    reference_probabilities = {name: [float(p) for p in values] for name, values in reference["alone"].items()}
    reference_log_probabilities = {name: [float(v) for v in values]
                                   for name, values in reference["alone_log_probabilities"].items()}
    (tmp_path / "native.json").write_text(json.dumps(
        {"answers": first["response"]["answers"], "option_probabilities": native_probabilities,
         "option_log_probabilities": native_log_probabilities}, indent=2))
    (tmp_path / "reference.json").write_text(json.dumps(
        {"answers": reference["record"]["answers"], "option_probabilities": reference_probabilities,
         "option_log_probabilities": reference_log_probabilities}, indent=2))
    record_evidence("native", {"text": json.dumps(first["response"], indent=2),
                               "option_probabilities": native_probabilities,
                               "option_log_probabilities": native_log_probabilities})
    record_evidence("reference", {"reference_text": json.dumps(reference["record"], indent=2, default=float),
                                  "option_probabilities": reference_probabilities,
                                  "option_log_probabilities": reference_log_probabilities})
    quantized = manifest.get("quantization", "none") == "fp8"
    probability_tolerance = FP8_PROBABILITY_TOLERANCE if quantized else PROBABILITY_TOLERANCE
    log_mass_tolerance = FP8_LOG_MASS_TOLERANCE if quantized else LOG_MASS_TOLERANCE
    record_evidence("thresholds", {"max_option_probability_error": probability_tolerance,
                                   "max_option_log_mass_error": log_mass_tolerance})

    names = list(record["questions"])
    # One score and one answer per question, in record order, and nothing else.
    assert [s["question_id"] for s in first["scores"]] == names
    assert list(first["response"]["answers"]) == names == list(reference["record"]["answers"])
    expected_input_tokens = reference["record"]["usage"]["input_tokens"]
    checks = [
        {"name": "input_tokens", "label": "Input tokens (usage)", "scope": "independent_reference",
         "actual": first["response"]["usage"]["input_tokens"], "operator": "==",
         "expected": expected_input_tokens,
         "passed": first["response"]["usage"] == reference["record"]["usage"]
                   and second["response"]["usage"] == reference["record"]["usage"]},
        {"name": "result_input_tokens", "label": "StructuredDecisionResult::input_tokens",
         "scope": "independent_reference",
         "actual": first["input_tokens"], "operator": "==",
         "expected": expected_input_tokens,
         "passed": first["input_tokens"] == expected_input_tokens
                   and second["input_tokens"] == expected_input_tokens},
    ]
    for score in first["scores"]:
        name = score["question_id"]
        question = record["questions"][name]
        assert score["option_ids"] == _option_ids(question), name
        native_p = np.asarray(score["probabilities"], dtype=np.float64)
        reference_p = np.asarray(reference_probabilities[name], dtype=np.float64)
        native_l = np.asarray(score["logits"], dtype=np.float64)
        reference_l = np.asarray(reference_log_probabilities[name], dtype=np.float64)
        assert native_p.shape == reference_p.shape == native_l.shape == reference_l.shape, name
        assert np.isfinite(native_p).all() and np.isfinite(native_l).all(), name
        error = float(np.abs(native_p - reference_p).max())
        # The log of the options' summed probability at the answer slot: it moves when the vocabulary
        # normalization does, which the option probabilities cannot show.
        mass_error = abs(_log_mass(native_l) - _log_mass(reference_l))
        from_logits = float(np.abs(np.exp(native_l - _log_mass(native_l)) - native_p).max())
        same_choice = int(np.argmax(native_p)) == int(np.argmax(reference_p))
        answer_error, same_fields = _answer_difference(first["response"]["answers"][name],
                                                       reference["record"]["answers"][name], question)
        consistent = _answer_matches_scores(first["response"]["answers"][name], score)
        checks += [
            {"name": f"{name}_max_probability_error", "label": f"{name}: largest option probability error",
             "scope": "independent_reference", "actual": error, "operator": "<=",
             "expected": probability_tolerance, "passed": error <= probability_tolerance},
            {"name": f"{name}_top_option", "label": f"{name}: same most likely option",
             "scope": "independent_reference", "actual": int(same_choice), "operator": "==", "expected": 1,
             "passed": same_choice},
            {"name": f"{name}_answer_fields", "label": f"{name}: answer has system_one's fields, choice and legend",
             "scope": "independent_reference", "actual": int(same_fields), "operator": "==", "expected": 1,
             "passed": same_fields},
            {"name": f"{name}_answer_error", "label": f"{name}: largest answer value error vs system_one",
             "scope": "independent_reference", "actual": answer_error, "operator": "<=",
             "expected": probability_tolerance, "passed": answer_error <= probability_tolerance},
            {"name": f"{name}_log_mass_error", "label": f"{name}: options' log-probability mass error",
             "scope": "independent_reference", "actual": mass_error, "operator": "<=",
             "expected": log_mass_tolerance, "passed": mass_error <= log_mass_tolerance},
            {"name": f"{name}_answer_from_scores", "label": f"{name}: answer derived from the returned scores",
             "scope": "contract", "actual": consistent, "operator": "==", "expected": True,
             "passed": consistent},
            {"name": f"{name}_probabilities_from_log_probabilities",
             "label": f"{name}: probabilities are the softmax of the returned log-probabilities",
             "scope": "contract", "actual": from_logits <= 1e-6, "operator": "==", "expected": True,
             "passed": from_logits <= 1e-6},
        ]
    record_evidence("reference_comparison", {
        "label": "option probabilities of every question", "scope": "independent_reference", "enforced": True,
        "native": tmp_path / "native.json", "reference": tmp_path / "reference.json", "checks": checks})
    failed = [check["label"] for check in checks if not check["passed"]]
    assert not failed, failed
