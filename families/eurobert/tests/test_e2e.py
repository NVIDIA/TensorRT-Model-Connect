# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare native EuroBERT token scores with Transformers on pinned inputs."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_enabled, evidence_stage, record_evidence
from tools.variant_coverage import covers_variant

FAMILY = "eurobert"
TASKS = frozenset({"text_to_head_scores"})
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST_ROOT = TEST_ROOT / "manifests"

# Across all four cases on B300 PCIe with TensorRT 11.4, the largest healthy
# error was 1.04e-5. Omitting RoPE yielded at least 1.98 absolute logit error
# on each case, including the negative example. Manifests of other variants set
# their own "logit_max_abs" and "logit_cosine_min".
_LOGIT_TOLERANCE = 2e-4
_COSINE_FLOOR = 0.99999

_TOKENIZER_PROBES = (
    "HelloWorld helloWorld HELLOworld helloWORLD camelCaseIdentifier",
    "don't I'M they'RE we'Ve she'LL he'd it's",
    "1234567 12 3 1,234.56 +49 30 1234567 2024-11-03T14:22:05Z",
    "...\n\n/// //\n !!! ?!/\r\n# $%^&*()_+-=[]{};:'\",.<>/?\\|`~",
    "a  b   c\t\td \u00a0e\u3000f  \n  \n  x  ",
    "it'ſ he'ſt a𑼄b aᲉb a𖺠b",
    "e\u0301 cafe\u0301 \u0301x Ǆǅǆ",
    "Ελληνικά ΑΒΓ αβγ Иван ИВАН Zażółć ŁÓDŹ Příliš žluťoučký Árvíztűrő Șțăîâ",
    "中文测试 日本語 한국어 עברית العربية हिन्दी ไทย",
    "emoji 👍🏽 👨\u200d👩\u200d👧 🇩🇪 ❤\ufe0f",
    "a<|end_of_text|>b  <|mask|>\u00a0 <|pad|> <|begin_of_text|>",
    "https://example.com/path?q=1#frag user@example.org 2001:db8::1 00:1A:2B:3C:4D:5E",
)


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
_ELSEWHERE = "other-families"


def _selected_cases(config) -> tuple[list[str], bool]:
    model_filters = set()
    for raw in config.getoption("--e2e-model") or []:
        model_filters.update(item.strip() for item in str(raw).split(",") if item.strip())
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        model_filters.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    testcase_filters = set()
    for raw in config.getoption("--e2e-testcase") or []:
        testcase_filters.update(item.strip() for item in str(raw).split(",") if item.strip())
    if not model_filters and not testcase_filters:
        return sorted(CASES), False
    selected = []
    for name, (_, manifest, _) in CASES.items():
        model_match = (
            not model_filters
            or FAMILY in model_filters
            or name in model_filters
            or manifest["name"] in model_filters
        )
        if model_match and (not testcase_filters or name in testcase_filters):
            selected.append(name)
    ours = {FAMILY, *CASES, *(manifest["name"] for _, manifest, _ in CASES.values())}
    owned_selection = model_filters & ours or testcase_filters & set(CASES)
    if owned_selection and not selected:
        raise pytest.UsageError("EuroBERT E2E filters match none of its testcases")
    if not model_filters or model_filters & ours:
        return sorted(selected), True
    return [], True


def _variant(manifest: dict) -> tuple[str, str]:
    return manifest["precision"], manifest.get("quantization") or "none"


def pytest_generate_tests(metafunc) -> None:
    if "case_name" in metafunc.fixturenames:
        names, enabled = _selected_cases(metafunc.config)
        # Each E2E test covers the cases of the manifests of its variant.
        variant = getattr(metafunc.function, "trtmc_variant", None)
        names = [name for name in names if variant in (None, _variant(CASES[name][1]))]
        parameters = names or [_ELSEWHERE]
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
        metafunc.parametrize("case_name", parameters, ids=names or None)


def _required_path(value: str | None, label: str) -> Path:
    assert value, f"selected {FAMILY} E2E requires {label}"
    path = Path(value)
    assert path.exists(), f"selected {FAMILY} E2E {label} does not exist: {path}"
    return path


def _model_dir(manifest: dict) -> Path:
    from huggingface_hub import snapshot_download

    try:
        snapshot = snapshot_download(
            repo_id=manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
        )
    except Exception as error:
        raise AssertionError(
            f"selected {FAMILY} E2E requires the exact cached checkpoint {manifest['hf_id']}"
        ) from error
    return Path(snapshot)


def _runtime(manifest: dict) -> tuple[Path, Path, Path]:
    binary = _required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    runtime_root = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    native_build = _required_path(
        os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR"
    )
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file()
    assert (runtime_root / f"libtrtmc_model_{FAMILY}.so").is_file()
    assert int(manifest["tensor_parallel_size"]) == 1
    return binary, runtime_root, native_build


@lru_cache(maxsize=None)
def _bundle(model_dir: Path, manifest_path: Path, output_dir: Path) -> Path:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    bundle = output_dir / manifest["bundle"]
    build(
        BuildRequest(
            model_dir=model_dir,
            output_path=bundle,
            family=FAMILY,
            task=manifest["task"],
            precision=manifest["precision"],
            max_sequence_length=int(manifest["max_sequence_length"]),
            tensor_parallel_size=int(manifest["tensor_parallel_size"]),
            quantization=manifest.get("quantization"),
        )
    )
    return bundle


def _run(
    invocation: list[str], runtime_root: Path, *, check: bool = True
) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(
        value for value in (str(runtime_root), env.get("LD_LIBRARY_PATH", "")) if value
    )
    completed = subprocess.run(
        invocation, check=check, capture_output=True, text=True, env=env, timeout=3600
    )
    record_evidence("commands", {"argv": invocation[:4] + ["..."]})
    return completed


def _json_line(completed: subprocess.CompletedProcess) -> dict:
    payloads = []
    for line in completed.stdout.splitlines():
        start = line.find("{")
        if start >= 0:
            try:
                payloads.append(json.loads(line[start:]))
            except json.JSONDecodeError:
                pass
    assert len(payloads) == 1, f"expected one JSON result, got: {completed.stdout[-1000:]}"
    return payloads[0]


@lru_cache(maxsize=None)
def _tokenizer(model_dir: str):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    return tokenizer


def _reference_ids(model_dir: Path, texts: list[str]) -> list[list[int]]:
    tokenizer = _tokenizer(str(model_dir))
    return [tokenizer.encode(text).ids for text in texts]


def _entities(logits: np.ndarray, text: str, id2label: dict, model_dir: Path) -> str:
    """Show predicted BIO spans as exact substrings of the submitted text."""
    encoded = _tokenizer(str(model_dir)).encode(text)
    spans: list[tuple[str, int, int]] = []
    active = False
    for label_id, (start, end) in zip(logits.argmax(axis=1), encoded.offsets, strict=True):
        prefix, _, kind = id2label[str(int(label_id))].partition("-")
        if start == end or prefix not in ("B", "I"):
            active = False
            continue
        join_previous = False
        if active and spans[-1][0] == kind:
            _, previous_start, previous_end = spans[-1]
            # A model may emit B for each piece of one word. Present contiguous
            # pieces as the original substring while keeping the raw BIO logits.
            same_word = (
                start < previous_end
                or 0 < start == previous_end
                and not text[start - 1].isspace()
                and not text[start].isspace()
            )
            join_previous = prefix == "I" or same_word
        if join_previous:
            spans[-1] = (kind, previous_start, max(previous_end, end))
        else:
            spans.append((kind, start, end))
        active = True
    lines = [f"{kind}: {text[start:end].strip()}" for kind, start, end in spans]
    return "\n".join(lines) if lines else "No chemical entities predicted"


def _check_tokenizer(
    native_build: Path, runtime_root: Path, model_dir: Path, texts: list[str], tmp_path: Path
) -> None:
    probe = tmp_path / "tokenizer_probes.json"
    probe.write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
    # Built on demand: CI lanes build only the SDK consumers of a family by name.
    assert (native_build / "CMakeCache.txt").is_file(), native_build
    target = f"test_{FAMILY}_tokenizer_checkpoint"
    build_command = ["cmake", "--build", str(native_build), "--target", target, "--parallel", "8"]
    record_evidence("commands", {"argv": build_command})
    subprocess.run(build_command, check=True, text=True, timeout=600)
    checkers = [path for path in native_build.rglob(target) if path.is_file()]
    assert len(checkers) == 1, checkers
    completed = _run(
        [str(checkers[0]), str(model_dir / "tokenizer.json"), str(probe)], runtime_root
    )
    native = [json.loads(line) for line in completed.stdout.splitlines()]
    expected = _reference_ids(model_dir, texts)
    assert len(native) == len(expected)
    native_ids = [item["ids"] for item in native]
    mismatches = sum(got != want for got, want in zip(native_ids, expected, strict=True))
    record_evidence("tokenizer", {"texts": len(texts), "tokens": sum(len(ids) for ids in expected)})
    if evidence_enabled():
        native_path = tmp_path / "native_token_ids.npy"
        reference_path = tmp_path / "reference_token_ids.npy"
        for path, sequences in ((native_path, native_ids), (reference_path, expected)):
            np.save(path, np.array([token for ids in sequences for token in ids], dtype=np.int32))
        record_evidence(
            "reference_comparison",
            {
                "label": "Token IDs across the input and tokenizer probes",
                "scope": "independent_reference",
                "enforced": True,
                "native": native_path,
                "reference": reference_path,
                "checks": [
                    {
                        "name": "tokenizer_sequence_mismatches",
                        "label": "Token sequences that differ",
                        "scope": "independent_reference",
                        "actual": mismatches,
                        "operator": "==",
                        "expected": 0,
                        "passed": mismatches == 0,
                    }
                ],
            },
        )
    for text, got, want in zip(texts, native_ids, expected, strict=True):
        assert got == want, f"native tokenizer differs on {text[:80]!r}: {got}"


def _check_payload(payload: dict, tokens: int, labels: int) -> np.ndarray:
    assert payload["task"] == "text_to_head_scores"
    assert payload["score_kind"] == "logit"
    assert payload["pooling"] == "none" and payload["normalization"] == "none"
    assert [int(value) for value in payload["shape"]] == [tokens, labels]
    values = np.asarray(payload["values"], dtype=np.float64)
    assert values.size == tokens * labels and np.isfinite(values).all()
    return values.reshape(tokens, labels)


def _reference_logits(model_dir: Path, input_file: Path, tmp_path: Path) -> np.ndarray:
    source = os.environ.get("TRTMC_REFERENCE_SOURCE_DIR")
    assert source, "provide the offline Transformers source declared by reference-source.json"
    output = tmp_path / "reference_output.npy"
    command = [
        sys.executable,
        "-I",
        str(TEST_ROOT / "transformers_reference.py"),
        str(Path(source).resolve()),
        str(model_dir.resolve()),
        str(input_file),
        str(output),
        "cuda",
    ]
    subprocess.run(command, check=True, timeout=600)
    return np.load(output, allow_pickle=False).astype(np.float64)


def _check_logits(
    native: np.ndarray, reference: np.ndarray, tmp_path: Path, manifest: dict
) -> dict:
    tolerance = float(manifest.get("logit_max_abs", _LOGIT_TOLERANCE))
    floor = float(manifest.get("logit_cosine_min", _COSINE_FLOOR))
    assert native.shape == reference.shape
    difference = np.abs(native - reference)
    cosine = float(
        np.sum(native * reference) / (np.linalg.norm(native) * np.linalg.norm(reference))
    )
    ordered = np.sort(reference, axis=1)
    margin = ordered[:, -1] - ordered[:, -2]
    decided = margin > 2 * tolerance
    agree = native.argmax(axis=1) == reference.argmax(axis=1)
    mismatches = int((decided & ~agree).sum())
    measured = {
        "max_abs": float(difference.max()),
        "mean_abs": float(difference.mean()),
        "cosine": cosine,
        "tokens": int(native.shape[0]),
        "decided_tokens": int(decided.sum()),
        "label_agreement": float(agree.mean()),
        "decided_label_mismatches": mismatches,
    }
    record_evidence("compare", measured)
    record_evidence(
        "thresholds",
        {
            "logit_max_abs": tolerance,
            "logit_cosine_min": floor,
            "decided_top2_margin": 2 * tolerance,
        },
    )
    if evidence_enabled():
        pair = {}
        for role, values in (("native", native), ("reference", reference)):
            path = tmp_path / f"{role}_logits.npy"
            np.save(path, values.astype(np.float32), allow_pickle=False)
            pair[role] = path
        record_evidence(
            "reference_comparison",
            {
                "label": f"Logits of {native.shape[0]} tokens x {native.shape[1]} labels",
                "scope": "independent_reference",
                "enforced": True,
                **pair,
                "checks": [
                    {
                        "name": "logit_cosine",
                        "label": "Cosine similarity of all logits",
                        "scope": "independent_reference",
                        "actual": cosine,
                        "operator": ">=",
                        "expected": floor,
                        "passed": cosine >= floor,
                    },
                    {
                        "name": "logit_max_abs_error",
                        "label": "Largest |native - reference| logit",
                        "scope": "independent_reference",
                        "actual": measured["max_abs"],
                        "operator": "<=",
                        "expected": tolerance,
                        "passed": measured["max_abs"] <= tolerance,
                    },
                    {
                        "name": "decided_label_mismatches",
                        "label": "Labels that differ where the reference top-2 margin exceeds twice the tolerance",
                        "scope": "independent_reference",
                        "actual": mismatches,
                        "operator": "==",
                        "expected": 0,
                        "passed": mismatches == 0,
                    },
                ],
            },
        )
    print(f"{FAMILY} parity: {measured}")
    assert cosine >= floor, f"{FAMILY} logit cosine {cosine}"
    assert measured["max_abs"] <= tolerance, (
        f"{FAMILY} logits differ from the reference by {measured['max_abs']}"
    )
    assert agree[decided].all(), (
        f"{FAMILY} labels differ on decided tokens {np.nonzero(decided & ~agree)[0][:20]}"
    )
    return measured


def _require_collected_cases(request) -> None:
    requested = {
        name.strip()
        for raw in request.config.getoption("--e2e-testcase") or []
        for name in raw.split(",")
        if name.strip()
    }
    collected = {
        item.callspec.params.get("case_name")
        for item in request.session.items
        if re.fullmatch(r"test_.*e2e", getattr(item, "originalname", "") or "")
        and hasattr(item, "callspec")
    }
    collected.discard(_ELSEWHERE)
    if missing := requested - collected:
        pytest.fail(f"selected E2E case was not collected: {', '.join(sorted(missing))}")


@covers_variant(precision="fp32")
def test_official_checkpoint_e2e(case_name: str, tmp_path: Path, tmp_path_factory, request) -> None:
    _check_case(case_name, tmp_path, tmp_path_factory, request)


@covers_variant(precision="fp16")
def test_fp16_official_checkpoint_e2e(
    case_name: str, tmp_path: Path, tmp_path_factory, request
) -> None:
    _check_case(case_name, tmp_path, tmp_path_factory, request)


@covers_variant(precision="fp16", quantization="fp8")
def test_fp8_official_checkpoint_e2e(
    case_name: str, tmp_path: Path, tmp_path_factory, request
) -> None:
    _check_case(case_name, tmp_path, tmp_path_factory, request)


def _check_case(case_name: str, tmp_path: Path, tmp_path_factory, request) -> None:
    _require_collected_cases(request)
    if case_name == _ELSEWHERE:
        pytest.skip("selectors name other families' cases")
    manifest_path, manifest, case = CASES[case_name]
    model_dir = _model_dir(manifest)
    record_evidence(
        "checkpoint", {"hf_id": manifest["hf_id"], "hf_revision": manifest["hf_revision"]}
    )
    binary, runtime_root, native_build = _runtime(manifest)
    input_file = tmp_path / "input.txt"
    input_file.write_bytes(case["prompt"].encode("utf-8"))
    text = input_file.read_bytes().decode("utf-8")
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    labels = len(config["id2label"])
    (ids,) = _reference_ids(model_dir, [text])
    record_evidence(
        "inputs",
        {"prompt": text, "manifest": manifest["name"], "case": case_name, "tokens": len(ids)},
    )
    limit = int(manifest["max_sequence_length"])
    assert 0 < len(ids) <= limit
    if case_name.startswith("euromed-context-limit"):
        assert len(ids) == limit
    with evidence_stage("tokenizer"):
        _check_tokenizer(
            native_build, runtime_root, model_dir, [text, *_TOKENIZER_PROBES], tmp_path
        )
    with evidence_stage("build"):
        bundle = _bundle(model_dir, manifest_path, tmp_path_factory.getbasetemp())
    with evidence_stage("native"):
        common = ["--runtime-root", str(runtime_root)]
        cli = _json_line(
            _run([str(binary), "encode", str(bundle), *common, "--text", text], runtime_root)
        )
        native = _check_payload(cli, len(ids), labels)
        record_evidence(
            "native",
            {
                "text": _entities(native, text, config["id2label"], model_dir),
                "logits": native.astype(np.float32),
            },
        )
        by_ids = _json_line(
            _run(
                [str(binary), "encode", str(bundle), *common, "--token-ids", json.dumps(ids)],
                runtime_root,
            )
        )
        np.testing.assert_allclose(
            _check_payload(by_ids, len(ids), labels), native, rtol=0, atol=1e-6
        )
        if len(ids) == limit:
            too_long = _run(
                [
                    str(binary),
                    "encode",
                    str(bundle),
                    *common,
                    "--token-ids",
                    json.dumps(ids + ids[-1:]),
                ],
                runtime_root,
                check=False,
            )
            assert too_long.returncode != 0
            assert f"this bundle accepts at most {limit}" in too_long.stderr
        for language in ("c", "cpp"):
            consumer = _required_path(
                str(native_build / f"test_{FAMILY}_sdk_{language}"), f"the {language} consumer"
            )
            result = _json_line(
                _run([str(consumer), str(bundle), str(runtime_root), text], runtime_root)
            )
            np.testing.assert_allclose(
                _check_payload(result, len(ids), labels), native, rtol=1e-6, atol=1e-6
            )
    with evidence_stage("reference"):
        reference = _reference_logits(model_dir, input_file, tmp_path)
        record_evidence(
            "reference",
            {
                "mode": "hf_transformers",
                "tokenizer": "AutoTokenizer and tokenizer.json IDs and decoding agree",
                "reference_text": _entities(reference, text, config["id2label"], model_dir),
                "token_ids": ids,
                "logits": reference.astype(np.float32),
            },
        )
    with evidence_stage("compare"):
        _check_logits(native, reference, tmp_path, manifest)
