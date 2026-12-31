# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from families.mra.checkpoint import SEQUENCE, TOKENIZER, TOKENIZER_REVISION, VOCABULARY
from families.mra.model import SPECIAL_IDS, tokenizer_path
from families.mra.support import TASK
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence

_MANIFESTS = {
    manifest["name"]: manifest
    for manifest in (
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
    )
}
# The FP32 manifest pins the checkpoint and the tokenizer; every manifest uses the same ones.
_MANIFEST = _MANIFESTS["mra-base-512-4"]
_CASES = {
    case["name"]: (manifest, case)
    for manifest in _MANIFESTS.values()
    for case in manifest["testcases"]
}


def _options(config, name):
    result = config.getoption(name, default=[]) or []
    values = [result] if isinstance(result, str) else result
    return {part.strip() for value in values for part in value.split(",") if part.strip()}


def _models(config):
    models = _options(config, "--e2e-model")
    selection_file = config.getoption("--e2e-models-file")
    if selection_file:
        models.update(
            line for raw in Path(selection_file).read_text(encoding="utf-8").splitlines()
            if (line := raw.strip()) and not line.startswith("#")
        )
    return models


def pytest_generate_tests(metafunc):
    if metafunc.function is not test_e2e:
        return
    models = _models(metafunc.config)
    testcases = _options(metafunc.config, "--e2e-testcase")
    if not models and not testcases:
        metafunc.parametrize("case_name", [])
        return
    cases = [
        name for name, (manifest, _) in _CASES.items()
        if (not models or models.intersection({"mra", manifest["name"], name}))
        and (not testcases or name in testcases)
    ]
    if models.intersection({"mra", *_MANIFESTS, *_CASES}) and not cases:
        raise pytest.UsageError("MRA selection did not match a testcase")
    if not models and not cases:
        cases = [None]
    metafunc.parametrize("case_name", cases)


def _stage_tokenizer(external_dir, cache):
    dependency, = _MANIFEST["external_files"]
    assert dependency == {
        "path": "roberta-base-tokenizer.json",
        "url": f"https://huggingface.co/{TOKENIZER}/resolve/{TOKENIZER_REVISION}/tokenizer.json",
    }
    artifact = Path(external_dir) / dependency["path"]
    snapshot = cache / ("models--" + TOKENIZER.replace("/", "--")) / "snapshots" / TOKENIZER_REVISION
    snapshot.mkdir(parents=True)
    shutil.copyfile(artifact, snapshot / "tokenizer.json")


@pytest.fixture(scope="module")
def setup_model(tmp_path_factory):
    from huggingface_hub import constants as hub_constants, snapshot_download
    from tokenizers import Tokenizer

    from .reference import load_reference

    checkpoint = Path(snapshot_download(
        repo_id=_MANIFEST["hf_id"], revision=_MANIFEST["hf_revision"], local_files_only=True,
    ))
    runtime_root = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    binary = Path(os.environ["TRTMC_BINARY"])
    assert binary.is_file()
    assert (runtime_root / "libtrtmc_model_mra.so").is_file()
    external_dir = os.environ.get("TRTMC_MRA_MODEL_DIR")
    bundles = {}

    def bundle_for(manifest):
        if manifest["name"] not in bundles:
            bundle = tmp_path_factory.mktemp("mra") / manifest["bundle"]
            with pytest.MonkeyPatch.context() as patch:
                if external_dir:
                    cache = tmp_path_factory.mktemp("mra-tokenizer-hub")
                    _stage_tokenizer(external_dir, cache)
                    patch.setattr(hub_constants, "HF_HUB_CACHE", str(cache))
                build(BuildRequest(
                    model_dir=checkpoint, output_path=bundle, family=manifest["family"],
                    task=manifest["task"], precision=manifest["precision"],
                    max_sequence_length=manifest["max_sequence_length"],
                    tensor_parallel_size=manifest["tensor_parallel_size"],
                ))
            bundles[manifest["name"]] = bundle
        return bundles[manifest["name"]]

    with pytest.MonkeyPatch.context() as patch:
        if external_dir:
            cache = tmp_path_factory.mktemp("mra-tokenizer-hub")
            _stage_tokenizer(external_dir, cache)
            patch.setattr(hub_constants, "HF_HUB_CACHE", str(cache))
        source = tokenizer_path()
        build_dir = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
        schema = subprocess.run(
            [str(build_dir / "test_mra_tokenizer_schema"), str(source)],
            capture_output=True, text=True, timeout=300, check=False,
        )
        assert schema.returncode == 0, schema.stderr
        tokenizer = Tokenizer.from_file(str(source))
    return bundle_for, binary, runtime_root, load_reference(checkpoint), tokenizer


# Three Blackwell/TensorRT 11.5.0.63 cases had worst error below 1e-4.
# The long case also rejects a reference mutation that removes coarse attention.
_LOGIT_ATOL = 0.01
# FP32 bounds; an fp16 manifest states its own in "thresholds".
# The full window repeats one word, so many coarse block scores tie at the selection cutoff.
_DEFAULT_LIMITS = {
    "logit_atol": _LOGIT_ATOL, "full_window_logit_atol": _LOGIT_ATOL, "max_top_token_mismatches": 0,
}


def _limits(manifest):
    extra = manifest.get("thresholds", {})
    unknown = set(extra) - set(_DEFAULT_LIMITS)
    assert not unknown, f"unknown MRA E2E thresholds: {sorted(unknown)}"
    return _DEFAULT_LIMITS | extra


def _check(name, label, actual, operator, expected, passed, *, scope="independent_reference"):
    return {
        "name": name, "label": label, "scope": scope,
        "actual": actual, "operator": operator, "expected": expected, "passed": passed,
    }


def _dense_negative_control(dense, reference, atol=_LOGIT_ATOL):
    separation = float(np.max(np.abs(dense - reference)))
    return _check(
        "dense_negative_control", "All-fine attention differs from the MRA reference",
        separation, ">=", 2 * atol, separation >= 2 * atol, scope="contract",
    )


def _comparison(tmp_path, actual, expected, native_top, reference_top, extra_checks,
                limits=_DEFAULT_LIMITS):
    files = {}
    for role, logits in (("native", actual), ("reference", expected)):
        path = tmp_path / f"{role}.npy"
        np.save(path, logits, allow_pickle=False)
        files[role] = path
    error = float(np.max(np.abs(actual - expected)))
    mismatches = int(np.count_nonzero(native_top != reference_top))
    atol, allowed = limits["logit_atol"], limits["max_top_token_mismatches"]
    checks = [
        _check("logit_error", "Maximum absolute logit error", error, "<=", atol, error <= atol),
        _check("top_token", "Top token mismatches", mismatches, "<=", allowed, mismatches <= allowed),
        *extra_checks,
    ]
    record_evidence("reference_comparison", {
        "label": "Selected-position vocabulary logits",
        "scope": "independent_reference",
        "enforced": True,
        **files,
        "checks": checks,
    })
    assert all(check["passed"] for check in checks), checks


def _cli(command):
    completed = subprocess.run(command, capture_output=True, text=True, timeout=300, check=False)
    assert completed.returncode == 0, completed.stderr
    json_lines = [line for line in completed.stdout.splitlines() if line.startswith("{")]
    assert json_lines, completed.stdout[-1000:]
    return json.loads(json_lines[-1])


def _fill_mask_contract(command, bundle, root, tmp_path, text, ids, native):
    raw = _cli([*command, "--token-ids", json.dumps(ids)])
    assert len(raw["positions"]) == 1 and raw["positions"][0]["token_id"] == SPECIAL_IDS["<mask>"]
    np.testing.assert_array_equal(np.asarray(raw["logits"], dtype=np.float32), native[0])
    failures = (
        (["--token-ids", "[]"], "MRA needs 1 to 512 input token IDs"),
        (["--token-ids", json.dumps([3] * 513)], "MRA needs 1 to 512 input token IDs"),
        (["--token-ids", "[50265]"], "MRA input token ID is outside the vocabulary"),
        (["--text", " word" * 511], "MRA text exceeds the available token window"),
        (["--text", b"invalid-\xff"], "MRA expected valid UTF-8"),
    )
    for args, diagnostic in failures:
        completed = subprocess.run([*command, *args], capture_output=True, timeout=300, check=False)
        assert completed.returncode != 0 and diagnostic.encode() in completed.stderr, completed.stderr

    native_build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    checks = []
    for language in ("c", "cpp"):
        logits_file = tmp_path / f"{language}-logits.bin"
        completed = subprocess.run(
            [str(native_build / f"test_mra_sdk_{language}"), str(bundle), str(root),
             text, str(logits_file)],
            capture_output=True, text=True, timeout=300, check=False,
        )
        assert completed.returncode == 0, completed.stderr
        sdk_logits = np.fromfile(logits_file, dtype=np.float32)
        assert sdk_logits.shape == (VOCABULARY,)
        differences = int(np.count_nonzero(sdk_logits != native[0]))
        checks.append(_check(
            f"sdk_{language}_differences", f"{language.upper()} SDK vs CLI logit mismatches",
            differences, "==", 0, differences == 0, scope="contract",
        ))
    return checks


def test_e2e(case_name, tmp_path, request):
    from .reference import run_reference

    wanted = _options(request.config, "--e2e-testcase")
    if wanted and not _models(request.config):
        matching = {item.callspec.params.get("case_name") for item in request.session.items
                    if hasattr(item, "callspec") and
                    re.fullmatch(r"test_.*e2e", getattr(item, "originalname", "") or "")}
        assert wanted <= matching, f"No collected testcases for {sorted(wanted - matching)}"
    if case_name is None:
        pytest.skip("Selected E2E cases belong to another collected family")
    bundle_for, binary, root, model, tokenizer = request.getfixturevalue("setup_model")
    manifest, case = _CASES[case_name]
    limits = _limits(manifest)
    bundle = bundle_for(manifest)
    text = case.get("context", "") * case.get("repeat", 0) + case["text"]
    input_path = tmp_path / "input.txt"
    input_path.write_text(text, encoding="utf-8")
    fed_text = input_path.read_text(encoding="utf-8")
    ids = tokenizer.encode(fed_text).ids
    assert 0 < len(ids) <= SEQUENCE
    if case_name.endswith("multiresolution"):
        assert len(ids) > 8 * 32  # More than 64 active block pairs, so coarse attention contributes.
    selected = [i for i, token in enumerate(ids) if token == SPECIAL_IDS["<mask>"]]
    selected = selected or list(range(len(ids)))
    record_evidence("inputs", {"text": fed_text, "input_file": input_path, "token_ids": ids, "selected_positions": selected})
    command = [str(binary), "encode", str(bundle), "--runtime-root", str(root), "--task", TASK]
    output = _cli([*command, "--text", fed_text])
    assert output["shape"] == [len(selected), VOCABULARY]
    assert output["score_kind"] == "logit"
    assert output["vocabulary_id"] == f"{TOKENIZER}@{TOKENIZER_REVISION}"
    assert [p["token_index"] for p in output["positions"]] == selected
    assert [p["token_id"] for p in output["positions"]] == [ids[index] for index in selected]
    assert [p["input_index"] for p in output["positions"]] == [
        -1 if index in (0, len(ids) - 1) else 0 for index in selected
    ]
    native = np.asarray(output["logits"], dtype=np.float32).reshape(len(selected), VOCABULARY)
    reference = run_reference(model, ids, selected)
    assert native.shape == reference.shape
    assert np.isfinite(native).all() and np.isfinite(reference).all()
    native_top = native.argmax(axis=1)
    reference_top = reference.argmax(axis=1)

    def predictions(best):
        return "\n".join(
            f"Position {index} ({tokenizer.id_to_token(ids[index])}): {tokenizer.decode([int(token)])}"
            for index, token in zip(selected, best, strict=True)
        )

    record_evidence("native", {"text": predictions(native_top), "token_ids": native_top.tolist()})
    record_evidence("reference", {
        "reference_text": predictions(reference_top), "reference_ids": reference_top.tolist(),
    })
    extra_checks = []
    if case_name.endswith("fill-mask"):
        extra_checks.extend(_fill_mask_contract(command, bundle, root, tmp_path, fed_text, ids, native))
        boundary_input = tmp_path / "full-window-input.txt"
        boundary_input.write_text(" word" * 509 + "<mask>", encoding="utf-8")
        full_text = boundary_input.read_text(encoding="utf-8")
        full_ids = tokenizer.encode(full_text).ids
        assert len(full_ids) == SEQUENCE and full_ids[-2] == SPECIAL_IDS["<mask>"]
        record_evidence("inputs", {
            "full_window": {"text": full_text, "input_file": boundary_input, "token_ids": full_ids},
        })
        boundary = _cli([*command, "--text", full_text])
        assert boundary["shape"] == [1, VOCABULARY]
        assert [p["token_id"] for p in boundary["positions"]] == [SPECIAL_IDS["<mask>"]]
        assert [p["input_index"] for p in boundary["positions"]] == [0]
        assert [p["token_index"] for p in boundary["positions"]] == [SEQUENCE - 2]
        boundary_reference = run_reference(model, full_ids, [SEQUENCE - 2])
        boundary_logits = np.asarray(boundary["logits"], dtype=np.float32)
        assert boundary_logits.shape == (VOCABULARY,)
        assert boundary_reference.shape == (1, VOCABULARY)
        assert np.isfinite(boundary_logits).all() and np.isfinite(boundary_reference).all()
        boundary_native_file = tmp_path / "full-window-native.npy"
        boundary_reference_file = tmp_path / "full-window-reference.npy"
        np.save(boundary_native_file, boundary_logits, allow_pickle=False)
        np.save(boundary_reference_file, boundary_reference[0], allow_pickle=False)
        record_evidence("full_window_outputs", {
            "native": boundary_native_file, "reference": boundary_reference_file,
        })
        error = float(np.max(np.abs(boundary_logits - boundary_reference[0])))
        extra_checks.append(_check(
            "full_window_logit_error", "Full 512-token window absolute logit error",
            error, "<=", limits["full_window_logit_atol"], error <= limits["full_window_logit_atol"],
        ))
    if case_name.endswith("multiresolution"):
        dense = run_reference(model, ids, selected, all_fine_blocks=True)
        extra_checks.append(_dense_negative_control(dense, reference, limits["logit_atol"]))
    _comparison(tmp_path, native, reference, native_top, reference_top, extra_checks, limits)
