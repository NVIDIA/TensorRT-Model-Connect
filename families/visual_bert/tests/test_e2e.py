# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""VisualBERT checkpoint parity through the public native Task."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from tensorrt_model_connect import BuildRequest, build

from tools.e2e_evidence import evidence_stage, record_evidence
from tools.variant_coverage import covers_variant

from .reference import load_reference, run_reference

MANIFESTS = {
    manifest["name"]: manifest
    for manifest in (
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(Path(__file__).with_name("manifests").glob("*.json"))
    )
}
# The FP32 manifest pins the checkpoint and the vocabulary; every manifest uses the same ones.
MANIFEST = MANIFESTS["visualbert-vqa-coco-pre"]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS.values() for case in manifest["testcases"]}
NO_CASE = "unmatched-visual-bert-testcase"
# Three healthy FP32 cases on GB300 / TensorRT 11.4.0.106 had max
# (token, relation) errors of (4.58e-5, 9.54e-6), (4.20e-5, 4.77e-7),
# and (1.49e-4, 3.58e-7) for default, aligned, and profile-limit inputs.
# Zeroed-region native controls on the same cases exceeded 9.35 and 0.0156.
# An fp16 or quantized manifest states its own bounds in "thresholds":
# "valid_token_max_abs" bounds only the rows whose text or region mask is one, and
# "masked_top_k" accepts the reference top masked token within the native top k.
DEFAULT_LIMITS = {
    "token_max_abs": 5e-4,
    "relation_max_abs": 5e-4,
    "valid_token_max_abs": float("inf"),
    "masked_top_k": 1,
}


def _limits(manifest):
    extra = manifest.get("thresholds", {})
    unknown = set(extra) - set(DEFAULT_LIMITS)
    assert not unknown, f"unknown VisualBERT E2E thresholds: {sorted(unknown)}"
    return {**DEFAULT_LIMITS, **{key: float(value) for key, value in extra.items()}}


def _selections(config, key):
    return {item.strip() for arg in config.getoption(key) for item in arg.split(",") if item.strip()}


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    selected = _selections(config, "--e2e-testcase")
    models = _selections(config, "--e2e-model")
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        models.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    params = []
    for name, (manifest, _) in CASES.items():
        if selected and name not in selected:
            continue
        if models and not {manifest["family"], manifest["name"], name} & models:
            continue
        marks = [] if selected or models else [pytest.mark.skip(reason="Select a VisualBERT E2E case")]
        params.append(pytest.param(name, id=name, marks=marks))
    if not params and ({MANIFEST["family"], *MANIFESTS} | CASES.keys()) & models:
        raise pytest.UsageError("VisualBERT test selection matched no case")
    if not params and selected and not models:
        params.append(pytest.param(NO_CASE, id=NO_CASE))
    metafunc.parametrize("case_name", params)


def _validate_selection(case_name, request):
    if case_name != NO_CASE:
        return
    picked = _selections(request.config, "--e2e-testcase")
    collected = {
        item.callspec.params.get("case_name", item.callspec.id)
        for item in request.session.items
        if hasattr(item, "callspec") and getattr(item, "originalname", "").endswith("e2e")
    }
    if not picked & collected:
        pytest.fail(f"No collected E2E testcase matches {sorted(picked)}")
    pytest.skip("VisualBERT is outside the selected E2E testcases")


def make_request(case, manifest, visual_width, tokenizer, path):
    rng = np.random.default_rng(case["region_seed"])
    features = rng.standard_normal((case["region_count"], visual_width), dtype=np.float32)
    fields = (
        "input_ids",
        "attention_mask",
        "token_type_ids",
        "visual_attention_mask",
        "visual_token_type_ids",
        "image_text_alignment",
    )
    data = {name: case[name] for name in fields if name in case}
    token_ids = tokenizer.encode(case["prompt"]).ids
    assert token_ids == case["input_ids"], "Visible prompt and fixture IDs differ"
    data["input_ids"] = token_ids
    if case.get("pad_to_limits"):
        text_padding = manifest["max_sequence_length"] - len(token_ids)
        data["input_ids"] = token_ids + [tokenizer.token_to_id("[PAD]")] * text_padding
        for field in ("attention_mask", "token_type_ids"):
            data[field] = data[field] + [0] * text_padding
        region_padding = case["region_count"] - len(data["visual_attention_mask"])
        data["visual_attention_mask"] = data["visual_attention_mask"] + [0] * region_padding
        data["visual_token_type_ids"] = data["visual_token_type_ids"] + [1] * region_padding
        unused_row = [-1] * len(data["image_text_alignment"][0])
        data["image_text_alignment"] = data["image_text_alignment"] + [unused_row] * region_padding
    data["visual_embeds"] = features.tolist()
    path.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    from huggingface_hub import snapshot_download
    from tokenizers import BertWordPieceTokenizer

    directory = Path(snapshot_download(
        MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
    ))
    vocab = Path(os.environ["TRTMC_VISUAL_BERT_MODEL_DIR"]) / MANIFEST["external_files"][0]["path"]
    tokenizer = BertWordPieceTokenizer(str(vocab), lowercase=True)
    model_config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    return directory, model_config["visual_embedding_dim"], tokenizer, load_reference(directory)


@pytest.fixture(scope="module")
def bundles(request, tmp_path_factory):
    """Build each manifest's bundle once, on first use."""
    built = {}

    def get(manifest):
        if manifest["name"] not in built:
            directory = request.getfixturevalue("checkpoint")[0]
            bundle = tmp_path_factory.mktemp("visual_bert_bundle") / manifest["bundle"]
            with evidence_stage("build"):
                build(BuildRequest(
                    model_dir=directory,
                    output_path=bundle,
                    family=manifest["family"],
                    task=manifest["task"],
                    precision=manifest["precision"],
                    quantization=manifest.get("quantization"),
                    max_sequence_length=manifest["max_sequence_length"],
                    tensor_parallel_size=manifest["tensor_parallel_size"],
                ))
            built[manifest["name"]] = bundle
        return built[manifest["name"]]

    return get


def _comparison(name, label, actual, operator, limit, passed):
    return {
        "name": name,
        "label": label,
        "scope": "independent_reference",
        "actual": actual,
        "operator": operator,
        "expected": limit,
        "passed": passed,
    }


def _compare(case, manifest, native, native_logits, reference, tmp_path):
    expected_tokens, expected_relations = reference
    actual_tokens = np.fromfile(native_logits, dtype=np.float32).reshape(native["shape"])
    actual_relations = np.asarray(native["seq_relationship_logits"], dtype=np.float32)
    assert native["relation_labels"] == ["matching", "non_matching"]
    assert actual_tokens.shape == expected_tokens.shape
    assert actual_relations.shape == expected_relations.shape
    for value in (actual_tokens, actual_relations, expected_tokens, expected_relations):
        assert np.isfinite(value).all()

    mask_position = case["input_ids"].index(103)
    native_top = int(actual_tokens[mask_position].argmax())
    reference_top = int(expected_tokens[mask_position].argmax())
    # Rank 0 is the native top token; ties do not lower the rank.
    reference_rank = int((actual_tokens[mask_position] > actual_tokens[mask_position][reference_top]).sum())
    assert reference_top == case["expected_masked_token_id"]
    files = {"native": tmp_path / "native.npz", "reference": tmp_path / "reference.npz"}
    for name, tokens, relations, top in (
        ("native", actual_tokens, actual_relations, native_top),
        ("reference", expected_tokens, expected_relations, reference_top),
    ):
        # Preserve an output preview within the report's per-file budget.
        # The comparison below always checks the full matrix.
        preview = tokens[mask_position : mask_position + 1] if tokens.nbytes > 16 * 1024**2 else tokens
        np.savez(files[name], prediction_logits=preview, seq_relationship_logits=relations)
        record_evidence(name, {
            "masked_position": mask_position,
            "full_logits_shape": tokens.shape,
            "top_token_id": top,
            "text": case["expected_masked_token"] if top == reference_top else f"Token ID {top}",
            "relation_logits": dict(zip(native["relation_labels"], relations.tolist(), strict=True)),
            "logits_file": files[name],
        })

    # Both heads are compared over their full output, including masked rows.
    token_error = float(np.max(np.abs(actual_tokens - expected_tokens)))
    relation_error = float(np.max(np.abs(actual_relations - expected_relations)))
    limits = _limits(manifest)
    token_limit, relation_limit = limits["token_max_abs"], limits["relation_max_abs"]
    request = json.loads((tmp_path / "request.json").read_text(encoding="utf-8"))
    valid = np.asarray(
        request.get("attention_mask", [1] * len(request["input_ids"]))
        + request.get("visual_attention_mask", [1] * len(request["visual_embeds"])),
        dtype=bool,
    )
    valid_error = float(np.max(np.abs(actual_tokens[valid] - expected_tokens[valid])))
    valid_limit, top_k = limits["valid_token_max_abs"], int(limits["masked_top_k"])
    checks = [
        _comparison("token_max_abs", "Vocabulary logits max absolute error",
                    token_error, "<=", token_limit, token_error <= token_limit),
        _comparison("relation_max_abs", "Relationship logits max absolute error",
                    relation_error, "<=", relation_limit, relation_error <= relation_limit),
    ]
    if np.isfinite(valid_limit):
        checks.append(_comparison("valid_token_max_abs", "Vocabulary logits max absolute error on unmasked rows",
                                  valid_error, "<=", valid_limit, valid_error <= valid_limit))
    if top_k == 1:
        checks.append(_comparison("masked_top_token", "Top masked token ID",
                                  native_top, "==", reference_top, native_top == reference_top))
    else:
        checks.append(_comparison("masked_top_token_rank", "Rank of the reference top masked token",
                                  reference_rank, "<", top_k, reference_rank < top_k))
    record_evidence("reference_comparison", {
        "label": case["name"],
        "scope": "independent_reference",
        "enforced": True,
        **files,
        "checks": checks,
    })
    assert token_error <= token_limit
    assert relation_error <= relation_limit
    assert valid_error <= valid_limit
    assert reference_rank < top_k and (top_k > 1 or native_top == reference_top)


def _assert_native_rejections(command, request_file, tmp_path):
    request = json.loads(request_file.read_text(encoding="utf-8"))
    ids = request["input_ids"]
    regions = request["visual_embeds"]
    shaped_error = "VisualBERT input shape is outside the engine profile"
    id_error = "VisualBERT input ID is outside its embedding table"
    failures = (
        ("oversized_mask", {"attention_mask": [256, *request["attention_mask"][1:]]},
         "attention_mask must contain only zero or one"),
        ("fractional_token", {"input_ids": [1.5, *ids[1:]]}, "input_ids must contain int64 values"),
        ("overflow_token", {"input_ids": [2**63, *ids[1:]]}, "input_ids must contain int64 values"),
        ("token_range", {"input_ids": [30522, *ids[1:]]}, id_error),
        ("segment_range", {"visual_token_type_ids": [2, 1, 1]}, id_error),
        ("nonfinite_region", {"visual_embeds": [[1e40, *regions[0][1:]], *regions[1:]]},
         "VisualBERT region features must be finite"),
        ("region_width", {"visual_embeds": [region[:-1] for region in regions]}, shaped_error),
        ("region_count", {
            "visual_embeds": [[0.0] * len(regions[0])] * (512 + 1),
            "visual_attention_mask": [], "visual_token_type_ids": [], "image_text_alignment": None,
        }, shaped_error),
        ("token_count", {
            "input_ids": [101] * 513, "attention_mask": [], "token_type_ids": [],
        }, shaped_error),
        ("alignment_range", {"image_text_alignment": [[len(ids), -1, -1], *request["image_text_alignment"][1:]]},
         "pretraining alignment index is out of range"),
    )
    result = subprocess.run([*command, "--unsupported-config"], capture_output=True, text=True, timeout=60)
    assert result.returncode == 1 and "unsupported_visual_bert_option" in result.stderr, result.stderr

    invalid = tmp_path / "invalid.json"
    discarded_logits = tmp_path / "invalid.bin"
    for label, overrides, diagnostic in failures:
        mutated = request | overrides
        if mutated.get("image_text_alignment") is None:
            mutated.pop("image_text_alignment", None)
        invalid.write_text(json.dumps(mutated, allow_nan=False), encoding="utf-8")
        result = subprocess.run([*command[:3], str(invalid), str(discarded_logits)], capture_output=True, text=True, timeout=60)
        assert result.returncode == 1 and diagnostic in result.stderr, (label, result.stderr)


@pytest.mark.gpu
@pytest.mark.trt
@covers_variant(precision="fp32")
@covers_variant(precision="fp16")
@covers_variant(precision="fp16", quantization="fp8")
def test_e2e(case_name, request, tmp_path):
    _validate_selection(case_name, request)
    _, visual_width, tokenizer, model = request.getfixturevalue("checkpoint")
    manifest, case = CASES[case_name]
    bundle = request.getfixturevalue("bundles")(manifest)
    assert case["reference_precision"] == "fp32"
    request_file = tmp_path / "request.json"
    make_request(case, manifest, visual_width, tokenizer, request_file)
    input_ids = json.loads(request_file.read_text(encoding="utf-8"))["input_ids"]
    record_evidence("inputs", {
        "prompt": case["prompt"],
        "input_file": request_file,
        "token_ids": input_ids,
        "region_shape": [case["region_count"], visual_width],
        "region_source": "Deterministic synthetic feature vectors",
    })
    record_evidence("checkpoint", {"hf_id": MANIFEST["hf_id"], "hf_revision": MANIFEST["hf_revision"]})
    program = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"]) / "test_visual_bert_sdk_cpp"
    native_logits = tmp_path / "predictions.bin"
    command = [str(program), str(bundle), os.environ["TRTMC_RUNTIME_ROOT"], str(request_file), str(native_logits)]
    record_evidence("commands", {"argv": command})
    with evidence_stage("native"):
        run = subprocess.run(command, check=False, capture_output=True, text=True, timeout=300)
        assert run.returncode == 0, run.stderr
        native = json.loads(run.stdout)
    with evidence_stage("reference"):
        reference = run_reference(model, request_file)
    with evidence_stage("compare"):
        _compare(case, manifest, native, native_logits, reference, tmp_path)
    if "image_text_alignment" in case and not case.get("pad_to_limits"):
        with evidence_stage("invalid_requests"):
            _assert_native_rejections(command, request_file, tmp_path)
