# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline TensorRT generation against the pinned Transformers reference."""

import zlib
import json
import os
from pathlib import Path
import subprocess

import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence


ROOT = Path(__file__).resolve().parent
MANIFESTS = {
    path.stem: json.loads(path.read_text()) for path in sorted((ROOT / "manifests").glob("*.json"))
}
# Every manifest builds the same pinned checkpoint, with its own quantization.
assert len({(m["hf_id"], m["hf_revision"]) for m in MANIFESTS.values()}) == 1
MANIFEST = MANIFESTS["north-micro-vision-instruct"]
OWNER = {case["name"]: m for m in MANIFESTS.values() for case in m["testcases"]}
CASES = {case["name"]: case for m in MANIFESTS.values() for case in m["testcases"]}


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    models = _selectors(metafunc.config, "--e2e-model")
    models_file = metafunc.config.getoption("--e2e-models-file", default=None)
    if models_file:
        models.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    testcases = _selectors(metafunc.config, "--e2e-testcase")
    selected = _selected_cases(models, testcases)
    if not (models or testcases or os.environ.get("TRTMC_E2E") == "1"):
        selected = [
            pytest.param(name, marks=pytest.mark.skip(reason="explicit E2E selection required"))
            for name in selected
        ]
    if testcases and not selected:
        selected = [None]
    metafunc.parametrize("case_name", selected)


def _selected_cases(models, testcases):
    common = {MANIFEST["family"], MANIFEST["hf_id"]}
    names = set(CASES)
    own = common | names | {m["name"] for m in MANIFESTS.values()}
    selected = [
        name
        for name in CASES
        if (not models or models.intersection(common | {OWNER[name]["name"], name}))
        and (not testcases or name in testcases)
    ]
    if not selected and (models & own or testcases & names):
        raise ValueError("explicit selection did not select a Cohere Compass E2E case")
    unknown = {name for name in testcases if name.startswith(MANIFEST["name"])} - names
    if unknown:
        raise ValueError(f"unknown Cohere Compass E2E cases: {sorted(unknown)}")
    return selected


def _selectors(config, option):
    return {
        name.strip()
        for value in config.getoption(option, default=[]) or []
        for name in value.split(",")
        if name.strip()
    }


def _check_testcase_selection(request, case_name):
    requested = _selectors(request.config, "--e2e-testcase")
    if not requested:
        return
    collected = {
        callspec.params.get("case_name", callspec.id)
        for item in request.session.items
        if (getattr(item, "originalname", "") or "").endswith("e2e")
        and (callspec := getattr(item, "callspec", None)) is not None
    }
    if missing := requested - collected:
        pytest.fail(f"Unknown E2E cases: {sorted(missing)}")
    if case_name is None:
        pytest.skip("Selected E2E cases belong to another family")


def _reference(case, image):
    reference = json.loads((ROOT / "data/reference.json").read_text())
    assert reference["revision"] == MANIFEST["hf_revision"]
    assert case["reference_backend"] == "golden_snapshot"
    assert reference["precision"] == case["reference_precision"] == OWNER[case["name"]]["precision"]
    assert reference["transformers"] == "5.16.0"
    matches = [
        row
        for row in reference["cases"]
        if row["image"] == image.name and row["prompt"] == case["prompt"]
    ]
    assert len(matches) == 1
    expected = matches[0]
    assert expected["image_crc32"] == zlib.crc32(image.read_bytes()), (
        "reference was generated from different image bytes"
    )
    assert expected["prompt"] == case["prompt"]
    assert expected["max_new_tokens"] == case["max_new_tokens"]
    assert len(expected["ids"]) > 1 and expected["text"]
    # A reference ends at EOS or, for a long answer, at the case's token budget.
    assert expected["ids"][-1] == 255001 or len(expected["ids"]) == case["max_new_tokens"]
    return expected


def test_reference_identity():
    for case in CASES.values():
        _reference(case, ROOT / case["test_image"])


def test_reference_rejects_different_image_bytes(tmp_path):
    case = CASES["north-micro-vision-instruct-ocr"]
    image = tmp_path / Path(case["test_image"]).name
    image.write_bytes(
        (ROOT / CASES["north-micro-vision-instruct-color"]["test_image"]).read_bytes()
    )
    with pytest.raises(AssertionError, match="different image bytes"):
        _reference(case, image)


def test_conflicting_explicit_selection_fails_instead_of_skips():
    with pytest.raises(ValueError, match="did not select"):
        _selected_cases({"cohere_compass"}, {"unrelated"})
    assert not _selected_cases({"unrelated"}, set())


def test_models_file_selects_generation_cases(tmp_path, monkeypatch):
    from types import SimpleNamespace

    models_file = tmp_path / "models.txt"
    models_file.write_text("# Selected models\ncohere_compass\n", encoding="utf-8")
    monkeypatch.delenv("TRTMC_E2E", raising=False)
    options = {"--e2e-models-file": str(models_file)}
    calls = []
    metafunc = SimpleNamespace(
        fixturenames=["case_name"],
        config=SimpleNamespace(getoption=lambda option, default=None: options.get(option, default)),
        parametrize=lambda _, values: calls.extend(values),
    )
    pytest_generate_tests(metafunc)
    assert calls == list(CASES)


def test_testcase_only_selection_rejects_unknown_cases(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.delenv("TRTMC_E2E", raising=False)
    selected = []
    name = "misspelled-case"
    options = {"--e2e-testcase": [name]}
    config = SimpleNamespace(getoption=lambda option, default=None: options.get(option, default))
    pytest_generate_tests(
        SimpleNamespace(
            fixturenames=["case_name"],
            config=config,
            parametrize=lambda _, cases: selected.extend(cases),
        )
    )
    assert selected == [None]
    request = SimpleNamespace(config=config, session=SimpleNamespace(items=[]))
    with pytest.raises(pytest.fail.Exception, match=name):
        _check_testcase_selection(request, None)

    for callspec in (
        SimpleNamespace(id=name, params={}),
        SimpleNamespace(id="display-label", params={"case_name": name}),
    ):
        request.session.items = [
            SimpleNamespace(originalname="test_other_family_e2e", callspec=callspec)
        ]
        with pytest.raises(pytest.skip.Exception, match="another family"):
            _check_testcase_selection(request, None)


@pytest.fixture(scope="module")
def bundles(tmp_path_factory):
    """Build each manifest's bundle once, when its first case runs."""
    built = {}

    def bundle_for(manifest):
        from huggingface_hub import snapshot_download

        if manifest["name"] not in built:
            root = tmp_path_factory.mktemp("cohere-compass-bundle")
            checkpoint = Path(
                snapshot_download(
                    manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
                )
            )
            bundle = root / manifest["bundle"]
            build(
                BuildRequest(
                    model_dir=checkpoint,
                    output_path=bundle,
                    family=manifest["family"],
                    task=manifest["task"],
                    precision=manifest["precision"],
                    tensor_parallel_size=manifest["tensor_parallel_size"],
                    max_sequence_length=manifest["max_sequence_length"],
                    quantization=manifest.get("quantization"),
                )
            )
            built[manifest["name"]] = bundle
        return built[manifest["name"]]

    return bundle_for


def _required_path(name, *, directory=False):
    value = os.environ.get(name)
    assert value, f"selected Cohere Compass E2E requires {name}"
    path = Path(value).resolve()
    assert path.is_dir() if directory else path.is_file(), name
    return path


def _run_json(command, runtime):
    environment = os.environ.copy()
    old_library_path = environment.get("LD_LIBRARY_PATH")
    environment["LD_LIBRARY_PATH"] = (
        f"{runtime}:{old_library_path}" if old_library_path else str(runtime)
    )
    run = subprocess.run(
        command, check=False, capture_output=True, text=True, env=environment, timeout=300
    )
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.e2e
def test_checkpoint_generation_e2e(case_name, request, tmp_path):
    _check_testcase_selection(request, case_name)
    case = CASES[case_name]
    image = ROOT / case["test_image"]
    expected = _reference(case, image)
    binary = _required_path("TRTMC_BINARY")
    runtime = _required_path("TRTMC_RUNTIME_ROOT", directory=True)
    record_evidence(
        "inputs",
        {
            "image": image,
            "prompt": case["prompt"],
            "max_new_tokens": case["max_new_tokens"],
            "temperature": 0,
        },
    )
    with evidence_stage("build"):
        bundle = request.getfixturevalue("bundles")(OWNER[case_name])
    with evidence_stage("native"):
        output = _run_json(
            [
                str(binary),
                "run",
                str(bundle),
                "--runtime-root",
                str(runtime),
                "--image",
                str(image),
                "--prompt",
                case["prompt"],
                "--max-new-tokens",
                str(case["max_new_tokens"]),
                "--temperature",
                "0",
            ],
            runtime,
        )
    native_ids = output["token_ids"]
    native_text = output["text"]
    reference_ids = expected["ids"]
    reference_text = expected["text"]
    record_evidence("native", {"text": native_text, "token_ids": native_ids})
    record_evidence(
        "reference",
        {
            "reference_text": reference_text,
            "reference_ids": reference_ids,
            "checkpoint_revision": MANIFEST["hf_revision"],
            "transformers": "5.16.0",
        },
    )
    native_file = tmp_path / "native-result.json"
    reference_file = tmp_path / "reference-result.json"
    native_file.write_text(json.dumps({"ids": native_ids, "text": native_text}))
    reference_file.write_text(json.dumps({"ids": reference_ids, "text": reference_text}))
    record_evidence(
        "reference_comparison",
        {
            "label": "Greedy generation",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_file,
            "reference": reference_file,
            "checks": [
                {
                    "name": key,
                    "label": label,
                    "scope": "independent_reference",
                    "actual": int(equal),
                    "operator": "==",
                    "expected": 1,
                    "passed": equal,
                }
                for key, label, equal in (
                    ("exact_tokens", "Exact token IDs", native_ids == reference_ids),
                    ("exact_text", "Exact decoded text", native_text == reference_text),
                )
            ],
        },
    )
    assert native_ids == reference_ids
    assert native_text == reference_text
