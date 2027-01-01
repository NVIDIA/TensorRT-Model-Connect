# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare native ProphetNet generation with the pinned Transformers reference."""

import json
import os
import struct
import subprocess
from pathlib import Path

import pytest
from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.bundle_writer import BUNDLE_MAGIC
from tools.e2e_evidence import evidence_stage, record_evidence
from tools.variant_coverage import covers_variant

ROOT = Path(__file__).parent
FAMILY = "prophetnet"
MANIFEST = json.loads(
    (ROOT / "manifests" / "prophetnet-large-uncased.json").read_text(encoding="utf-8")
)
FP16_MANIFEST = json.loads(
    (ROOT / "manifests" / "prophetnet-large-uncased-fp16.json").read_text(encoding="utf-8")
)
FP32_CASES = {case["name"]: case for case in MANIFEST["testcases"]}
FP16_CASES = {case["name"]: case for case in FP16_MANIFEST["testcases"]}
CASES = FP32_CASES | FP16_CASES
# Each test runs the cases of its own manifest.
TEST_CASES = {"test_reference_e2e": FP32_CASES, "test_fp16_e2e": FP16_CASES}


def _selector_set(items) -> set[str]:
    return {name.strip() for item in items or () for name in str(item).split(",") if name.strip()}


def _selection(config) -> tuple[set[str], set[str]]:
    models = _selector_set(config.getoption("--e2e-model"))
    model_file = config.getoption("--e2e-models-file")
    if model_file:
        models.update(
            line.strip()
            for line in Path(model_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    return models, _selector_set(config.getoption("--e2e-testcase"))


def pytest_generate_tests(metafunc) -> None:
    if "case_name" not in metafunc.fixturenames:
        return
    own = TEST_CASES[metafunc.function.__name__]
    models, cases = _selection(metafunc.config)
    if not models and not cases:
        metafunc.parametrize(
            "case_name",
            [
                pytest.param(name, marks=pytest.mark.skip(reason="explicit E2E selector required"))
                for name in own
            ],
        )
        return
    model_names = {FAMILY, MANIFEST["name"], FP16_MANIFEST["name"], *CASES}
    if (
        models
        and not (models & model_names)
        and not any(n.startswith("prophetnet-") for n in models)
    ):
        metafunc.parametrize("case_name", [])
        return
    unknown = {n for n in (models | cases) - model_names if n.startswith("prophetnet-")}
    if unknown:
        raise pytest.UsageError(f"Unknown ProphetNet E2E selectors: {sorted(unknown)}")
    allowed = [
        name
        for name in CASES
        if not models or models.intersection({FAMILY, _manifest_name(name), name})
    ]
    selected = [name for name in allowed if not cases or name in cases]
    excluded = (cases & CASES.keys()) - set(allowed)
    if excluded or (not selected and (models & model_names)):
        raise pytest.UsageError("The E2E selectors did not select the requested ProphetNet cases")
    metafunc.parametrize("case_name", [name for name in selected if name in own])


def _manifest_name(case: str) -> str:
    return MANIFEST["name"] if case in FP32_CASES else FP16_MANIFEST["name"]


def _required_path(name: str) -> Path:
    value = os.environ.get(name)
    assert value, f"selected ProphetNet E2E requires {name}"
    path = Path(value).resolve()
    assert path.exists(), f"selected ProphetNet E2E requires an existing {name}: {path}"
    return path


def _run_json(args, runtime: Path, stdin: str | None = None):
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        filter(None, (str(runtime), env.get("LD_LIBRARY_PATH", "")))
    )
    result = subprocess.run(
        [str(arg) for arg in args],
        input=stdin,
        text=True,
        capture_output=True,
        timeout=300,
        env=env,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    payloads = [line for line in result.stdout.splitlines() if line.startswith(("{", "["))]
    assert len(payloads) == 1, result.stdout[-4000:]
    return json.loads(payloads[0])


def _model_dir() -> tuple[Path, str]:
    from huggingface_hub import snapshot_download

    snapshot = Path(
        snapshot_download(
            repo_id=MANIFEST["hf_id"],
            revision=MANIFEST["hf_revision"],
            local_files_only=True,
        )
    )
    assert snapshot.name == MANIFEST["hf_revision"]
    return snapshot, MANIFEST["hf_revision"]


def _bundle_default_limit(bundle: Path) -> int:
    with bundle.open("rb") as stream:

        def read_exact(size: int) -> bytes:
            data = stream.read(size)
            assert len(data) == size, "Truncated ProphetNet bundle"
            return data

        assert read_exact(len(BUNDLE_MAGIC)) == BUNDLE_MAGIC
        header_length = struct.unpack("<Q", read_exact(8))[0]
        assert 0 < header_length <= 1024 * 1024
        header = json.loads(read_exact(header_length))
        payload_offset = stream.tell()
        runtime = header["sections"]["runtime.json"]
        assert 0 < runtime["length"] <= 4096 and runtime["offset"] >= 0
        stream.seek(payload_offset + runtime["offset"])
        value = json.loads(read_exact(runtime["length"]))["default_new_tokens"]
        assert type(value) is int
        return value


def _check_generation(
    tmp_path: Path, label: str, native: dict, reference: dict, source: dict
) -> None:
    native_path = tmp_path / f"{label}-native.json"
    reference_path = tmp_path / f"{label}-reference.json"
    native_path.write_text(
        json.dumps({"input": source, **native}, ensure_ascii=False), encoding="utf-8"
    )
    reference_path.write_text(
        json.dumps({"input": source, **reference}, ensure_ascii=False), encoding="utf-8"
    )
    native_ids = native["token_ids"]
    reference_ids = reference["token_ids"]
    token_mismatches = abs(len(native_ids) - len(reference_ids)) + sum(
        actual != expected for actual, expected in zip(native_ids, reference_ids)
    )
    text_mismatches = int(native["text"] != reference["text"])
    record_evidence(
        "reference_comparison",
        {
            "label": label,
            "scope": "independent_reference",
            "enforced": True,
            "input": source,
            "native": native_path,
            "reference": reference_path,
            "checks": [
                {
                    "name": "token_mismatches",
                    "label": "Token mismatches",
                    "scope": "independent_reference",
                    "actual": token_mismatches,
                    "operator": "==",
                    "expected": 0,
                    "passed": token_mismatches == 0,
                },
                {
                    "name": "text_mismatches",
                    "label": "Text mismatches",
                    "scope": "independent_reference",
                    "actual": text_mismatches,
                    "operator": "==",
                    "expected": 0,
                    "passed": text_mismatches == 0,
                },
            ],
        },
    )
    assert native_ids == reference_ids
    assert native["text"] == reference["text"]


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    directory, revision = _model_dir()
    runtime = _required_path("TRTMC_RUNTIME_ROOT")
    binary = _required_path("TRTMC_BINARY")
    native_dir = _required_path("TRTMC_NATIVE_BUILD_DIR")
    tmp = tmp_path_factory.mktemp("prophetnet")
    capacity = MANIFEST["max_sequence_length"]

    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    tokenizer_file = tmp / "tokenizer.json"
    from families.prophetnet.config import Config
    from families.prophetnet.model import _tokenizer

    raw_config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    config = Config.parse(raw_config, capacity)
    tokenizer_data = _tokenizer(directory, config)
    tokenizer_file.write_text(json.dumps(tokenizer_data), encoding="utf-8")
    prompts = [
        *(
            (ROOT / "data" / case["source_file"]).read_text(encoding="utf-8")
            for case in CASES.values()
        ),
        "",
        "Café résumé — ＡＢＣ １２３",
        "A中B CJK!",
        "don't can't it's I'm we've",
        "a\u00a0b\u200bc",
        "hi[SEP]there [MASK]",
        "[X_SEP] between [X_SEP] sentences",
        "[SEP][MASK][X_SEP]" * capacity + "discarded suffix",
        "🚀 test",
        "word " * 140,
        "Z" * 101,
    ]
    reference_ids = [tokenizer(p, truncation=True, max_length=capacity).input_ids for p in prompts]
    decoded_ids = [*reference_ids, *([i] for i in range(config.vocab)), [102, 1996, 2, 102, 0]]
    native = _run_json(
        [native_dir / "test_prophetnet_tokenizer", tokenizer_file],
        runtime,
        json.dumps(
            {
                "vocab": config.vocab,
                "capacity": capacity,
                "prompts": prompts,
                "tokens": decoded_ids,
            }
        ),
    )
    assert native["ids"] == reference_ids
    assert native["text"] == tokenizer.batch_decode(decoded_ids, skip_special_tokens=True)
    old_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        reference, info = AutoModelForSeq2SeqLM.from_pretrained(
            directory, local_files_only=True, dtype=torch.float32, output_loading_info=True
        )
        assert not any(info[key] for key in ("missing_keys", "unexpected_keys", "mismatched_keys"))
        yield binary, native_dir, runtime, reference.cuda().eval(), tokenizer, revision
    finally:
        torch.set_float32_matmul_precision(old_precision)


def _build_bundle(manifest: dict, tmp: Path) -> Path:
    directory, _ = _model_dir()
    bundle = tmp / manifest["bundle"]
    build(
        BuildRequest(
            model_dir=directory,
            output_path=bundle,
            family=FAMILY,
            task=manifest["task"],
            backend="trt",
            precision=manifest["precision"],
            tensor_parallel_size=manifest["tensor_parallel_size"],
            max_sequence_length=manifest["max_sequence_length"],
        )
    )
    return bundle


@pytest.fixture(scope="module")
def fp32_bundle(tmp_path_factory):
    return _build_bundle(MANIFEST, tmp_path_factory.mktemp("prophetnet-fp32"))


@pytest.fixture(scope="module")
def fp16_bundle(tmp_path_factory):
    return _build_bundle(FP16_MANIFEST, tmp_path_factory.mktemp("prophetnet-fp16"))


@pytest.mark.gpu
@covers_variant(precision="fp32")
def test_reference_e2e(case_name, request, tmp_path):
    import torch

    binary, native_dir, runtime, reference, tokenizer, revision = request.getfixturevalue(
        "checkpoint"
    )
    bundle = request.getfixturevalue("fp32_bundle")
    case = CASES[case_name]
    source_file = ROOT / "data" / case["source_file"]
    prompt = source_file.read_text(encoding="utf-8")
    steps = case["max_new_tokens"]
    capacity = MANIFEST["max_sequence_length"]
    record_evidence(
        "inputs", {"prompt": prompt, "source_file": source_file, "max_new_tokens": steps}
    )
    record_evidence(
        "checkpoint", {"hf_id": MANIFEST["hf_id"], "hf_revision": revision, "precision": "fp32"}
    )

    with evidence_stage("reference"), torch.inference_mode():
        source = tokenizer(prompt, truncation=True, max_length=capacity, return_tensors="pt").to(
            "cuda"
        )
        generated = reference.generate(**source, max_new_tokens=steps, do_sample=False)
        assert generated[0, 0].item() == reference.config.decoder_start_token_id
        reference_ids = generated[0, 1:].tolist()
        reference_text = tokenizer.decode(reference_ids, skip_special_tokens=True)
        assert reference_text.strip()
    record_evidence("reference", {"reference_text": reference_text, "reference_ids": reference_ids})
    expected = {"text": reference_text, "token_ids": reference_ids}

    with evidence_stage("native"):
        native = _run_json(
            [
                binary,
                "run",
                bundle,
                "--runtime-root",
                runtime,
                "--prompt",
                prompt,
                "--max-new-tokens",
                str(steps),
            ],
            runtime,
        )
    native_ids = native["token_ids"]
    native_text = native["text"]
    record_evidence("native", {"text": native_text, "token_ids": native_ids})
    original_request = {"text": prompt, "max_new_tokens": steps}
    _check_generation(
        tmp_path, "cli", {"text": native_text, "token_ids": native_ids}, expected, original_request
    )

    with evidence_stage("sdk"):
        c_result = _run_json(
            [native_dir / "test_prophetnet_sdk_c", bundle, runtime, prompt, str(steps)], runtime
        )
        ids = source.input_ids[0].tolist()
        pad = reference.config.pad_token_id
        padded = [pad, *ids, pad]
        cpp_requests = [
            {"text": prompt, "max_new_tokens": steps},
            {"tokens": ids, "max_new_tokens": steps},
            {"tokens": padded, "max_new_tokens": steps},
            *({"tokens": ids, "max_new_tokens": 3, "num_beams": beams} for beams in (1, 2, 3)),
            {"tokens": ids},
        ]
        cpp_results = _run_json(
            [native_dir / "test_prophetnet_sdk_cpp", bundle, runtime],
            runtime,
            json.dumps(cpp_requests),
        )
        assert len(cpp_results) == len(cpp_requests)
        with torch.inference_mode():
            default_limit = min(reference.generation_config.max_length - 1, capacity)
            assert _bundle_default_limit(bundle) == default_limit
            padded_input = torch.tensor([padded], device="cuda")
            alternatives = [
                reference.generate(
                    input_ids=padded_input,
                    attention_mask=padded_input.ne(pad).to(torch.long),
                    max_new_tokens=steps,
                    do_sample=False,
                )[0, 1:].tolist(),
                *(
                    reference.generate(
                        **source, max_new_tokens=3, num_beams=beams, do_sample=False
                    )[0, 1:].tolist()
                    for beams in (1, 2, 3)
                ),
                reference.generate(**source, max_new_tokens=default_limit, do_sample=False)[
                    0, 1:
                ].tolist(),
            ]
        comparisons = [
            ("sdk-c", c_result, reference_ids),
            ("sdk-cpp-text", cpp_results[0], reference_ids),
            ("sdk-cpp-tokens", cpp_results[1], reference_ids),
            *(
                (label, result, ids)
                for label, result, ids in zip(
                    (
                        "sdk-cpp-padded",
                        "sdk-cpp-greedy",
                        "sdk-cpp-beams-2",
                        "sdk-cpp-beams-3",
                        "sdk-cpp-default-limit",
                    ),
                    cpp_results[2:],
                    alternatives,
                    strict=True,
                )
            ),
        ]
        for (label, result, ids), payload in zip(
            comparisons, [original_request, *cpp_requests], strict=True
        ):
            assert result["task"] == MANIFEST["task"]
            oracle = {"text": tokenizer.decode(ids, skip_special_tokens=True), "token_ids": ids}
            _check_generation(
                tmp_path,
                label,
                {"text": result["text"], "token_ids": result["token_ids"]},
                oracle,
                payload,
            )


@pytest.mark.gpu
@covers_variant(precision="fp16")
def test_fp16_e2e(case_name, request, tmp_path):
    """The fp16 engine stays within the case's token-mismatch bound of the FP32 reference.

    Beam search can swap near-tied candidates in fp16, so an exact match is not required.
    """
    import torch

    binary, _, runtime, reference, tokenizer, revision = request.getfixturevalue("checkpoint")
    bundle = request.getfixturevalue("fp16_bundle")
    case = FP16_CASES[case_name]
    source_file = ROOT / "data" / case["source_file"]
    prompt = source_file.read_text(encoding="utf-8")
    steps = case["max_new_tokens"]
    bound = case["max_token_mismatches"]
    record_evidence(
        "inputs", {"prompt": prompt, "source_file": source_file, "max_new_tokens": steps}
    )
    record_evidence(
        "checkpoint", {"hf_id": MANIFEST["hf_id"], "hf_revision": revision, "precision": "fp16"}
    )
    with evidence_stage("reference"), torch.inference_mode():
        source = tokenizer(
            prompt,
            truncation=True,
            max_length=FP16_MANIFEST["max_sequence_length"],
            return_tensors="pt",
        ).to("cuda")
        generated = reference.generate(**source, max_new_tokens=steps, do_sample=False)
        reference_ids = generated[0, 1:].tolist()
        reference_text = tokenizer.decode(reference_ids, skip_special_tokens=True)
        assert reference_text.strip()
    record_evidence("reference", {"reference_text": reference_text, "reference_ids": reference_ids})

    with evidence_stage("native"):
        native = _run_json(
            [
                binary,
                "run",
                bundle,
                "--runtime-root",
                runtime,
                "--prompt",
                prompt,
                "--max-new-tokens",
                str(steps),
            ],
            runtime,
        )
    native_ids = native["token_ids"]
    record_evidence("native", {"text": native["text"], "token_ids": native_ids})
    mismatches = abs(len(native_ids) - len(reference_ids)) + sum(
        actual != expected for actual, expected in zip(native_ids, reference_ids)
    )
    native_path = tmp_path / "fp16-native.json"
    reference_path = tmp_path / "fp16-reference.json"
    native_path.write_text(json.dumps(native, ensure_ascii=False), encoding="utf-8")
    reference_path.write_text(
        json.dumps({"text": reference_text, "token_ids": reference_ids}, ensure_ascii=False),
        encoding="utf-8",
    )
    record_evidence(
        "reference_comparison",
        {
            "label": "cli-fp16",
            "scope": "independent_reference",
            "enforced": True,
            "input": {"text": prompt, "max_new_tokens": steps},
            "native": native_path,
            "reference": reference_path,
            "checks": [
                {
                    "name": "token_mismatches",
                    "label": "Token mismatches",
                    "scope": "independent_reference",
                    "actual": mismatches,
                    "operator": "<=",
                    "expected": bound,
                    "passed": mismatches <= bound,
                }
            ],
        },
    )
    print(f"{case_name}: {mismatches} token mismatches (bound {bound})")
    assert native["text"].strip()
    assert mismatches <= bound
