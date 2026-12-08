# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test the pinned BigBird checkpoint through the public Task API."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence


ROOT = Path(__file__).parent
MANIFESTS = {
    manifest["name"]: manifest
    for manifest in (
        json.loads(path.read_text()) for path in sorted((ROOT / "manifests").glob("*.json"))
    )
}
# Case name -> (manifest, case).
CASES = {
    case["name"]: (manifest, case)
    for manifest in MANIFESTS.values()
    for case in manifest["testcases"]
}
_FAMILY = "big_bird"
_VOCABULARY = 50358
# On two FP32 builds (TensorRT 11.4, B300, 21- and 875-token requests), the healthy
# max error was 2.67e-5. Removing the sparse global-block multiplicity produced
# 1.645 max error on the same sparse rows and bundle. A case may set its own bound.
_LOGIT_ATOL = 0.005


def _selectors(config, option):
    return {
        item.strip()
        for value in config.getoption(option) or ()
        for item in value.split(",")
        if item.strip()
    }


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    models = _selectors(metafunc.config, "--e2e-model")
    model_file = metafunc.config.getoption("--e2e-models-file")
    if model_file:
        models.update(
            item for line in Path(model_file).read_text().splitlines()
            if (item := line.strip()) and not item.startswith("#")
        )
    cases = _selectors(metafunc.config, "--e2e-testcase")
    if not models and not cases:
        metafunc.parametrize(
            "case_name",
            [pytest.param(name, marks=pytest.mark.skip(reason="select BigBird E2E explicitly"))
             for name in CASES],
        )
        return
    names = [
        name for name, (manifest, _) in CASES.items()
        if (not models or models.intersection({_FAMILY, manifest["name"], name}))
        and (not cases or name in cases)
    ]
    if models.intersection({_FAMILY, *MANIFESTS, *CASES}) and not names:
        raise pytest.UsageError("No BigBird case matches both E2E selectors")
    if not names and not models:
        # The session hook below distinguishes unknown case names from cases
        # owned by another family in the same collection.
        names = [None]
    metafunc.parametrize("case_name", names)


def _skip_other_family(request):
    requested = _selectors(request.config, "--e2e-testcase")
    collected = {
        item.callspec.params.get("case_name")
        for item in request.session.items
        if hasattr(item, "callspec") and "e2e" in item.name
    }
    unknown = requested - collected
    if unknown:
        pytest.fail(f"Unknown E2E cases: {sorted(unknown)}")
    pytest.skip("Selected E2E cases belong to another family")


def load_checkpoint(manifest):
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(
        repo_id=manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True,
    ))


@pytest.fixture(scope="module")
def bundles(tmp_path_factory):
    """One bundle per manifest, built on first use."""
    built = {}

    def bundle_path(manifest):
        if manifest["name"] not in built:
            output = tmp_path_factory.mktemp(manifest["name"]) / manifest["bundle"]
            build(BuildRequest(
                model_dir=load_checkpoint(manifest),
                output_path=output,
                family=_FAMILY,
                task=manifest["task"],
                precision=manifest["precision"],
                max_sequence_length=manifest["max_sequence_length"],
                tensor_parallel_size=manifest["tensor_parallel_size"],
                quantization=manifest.get("quantization"),
            ))
            built[manifest["name"]] = output
        return built[manifest["name"]]

    return bundle_path


def _case_input(case_name, tokenizer):
    _, case = CASES[case_name]
    question = case["prompt"]
    context = "I made soup for dinner."
    repeats = case.get("context_repeats", 0)
    if repeats:
        # Keep a mask in an interior block and the other in the second
        # segment of a natural-language pair.
        sentence = "The blue whale lives in the ocean and breathes air. "
        context = sentence * 16 + "In the ocean we saw a blue [MASK]. " + sentence * (repeats - 16)
    encoded = tokenizer(context, question, return_token_type_ids=True)
    # The mask replaces a whole word piece, including its leading metaspace.
    # Transformers can emit an extra metaspace when it splits an added token
    # off the end of a fragment. Remove it to mask a word-initial piece.
    records = list(zip(
        encoded["input_ids"], encoded["attention_mask"], encoded["token_type_ids"], strict=True,
    ))
    boundary = tokenizer.convert_tokens_to_ids("▁")
    for index in range(len(records) - 1, 0, -1):
        if records[index][0] == tokenizer.mask_token_id and records[index - 1][0] == boundary:
            del records[index - 1]
    ids, mask, segments = map(list, zip(*records, strict=True))
    positions = [index for index, token in enumerate(ids) if token == tokenizer.mask_token_id]
    # Keep masked-out keys in the actual SDK request in both attention modes.
    target = case.get("sequence_length", len(ids) + 3)
    padding = target - len(ids)
    assert 3 <= padding < 64
    ids += [tokenizer.pad_token_id] * padding
    mask += [0] * padding
    segments += [0] * padding
    assert len(positions) == (2 if repeats else 1) and segments[positions[-1]] == 1
    if repeats:
        assert 64 <= positions[0] < len(ids) - 64
    else:
        # The projection profile limits output rows independently of input
        # length. Repeating the mask crosses the sequence-length boundary
        # without changing the text or the token each row should predict.
        positions *= len(ids) + 1
    return {
        "prompt": f"{context} [SEP] {question}",
        "token_ids": ids,
        "attention_mask": mask,
        "segment_ids": segments,
        "blocked_attention": "none",
        "prediction_positions": positions,
    }


def _reference(model_dir, payload):
    import torch
    from transformers import BigBirdForPreTraining

    model = BigBirdForPreTraining.from_pretrained(
        model_dir, local_files_only=True, attn_implementation="eager",
    ).eval()
    with torch.inference_mode():
        logits = model(
            input_ids=torch.tensor([payload["token_ids"]]),
            attention_mask=torch.tensor([payload["attention_mask"]]),
            token_type_ids=torch.tensor([payload["segment_ids"]]),
        ).prediction_logits[0, payload["prediction_positions"]]
    return logits.numpy()


def _native(bundle, payload_path, output_path):
    runtime_root = Path(os.environ["TRTMC_RUNTIME_ROOT"]).resolve()
    build_dir = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"]).resolve()
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--target", "test_big_bird_runtime"],
        check=True, timeout=600,
    )
    runner = build_dir / "test_big_bird_runtime"
    command = [str(runner), str(bundle), str(runtime_root), str(payload_path), str(output_path)]
    record_evidence("commands", {"argv": command})
    result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=180)
    try:
        metadata = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise AssertionError(f"BigBird runner returned invalid metadata: {result.stdout}") from error
    return metadata


def _describe_predictions(tokenizer, logits):
    top_ids = np.argmax(logits, axis=1).tolist()
    return {
        "token_ids": top_ids,
        "text": ", ".join(tokenizer.decode([token]).strip() for token in top_ids),
    }


def _prompt_preview(prompt):
    if len(prompt) <= 200:
        return prompt
    tag = "[MASK]"
    snippets = []
    start = prompt.find(tag)
    while start >= 0:
        snippets.append(prompt[max(0, start - 38):start + len(tag) + 28].strip())
        start = prompt.find(tag, start + len(tag))
    return "… " + " … ".join(snippets)


def test_checkpoint_e2e(case_name, tmp_path, request):
    if case_name is None:
        _skip_other_family(request)
    from transformers import AutoTokenizer

    manifest, case = CASES[case_name]
    model_dir = load_checkpoint(manifest)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    payload = _case_input(case_name, tokenizer)
    payload_path = tmp_path / "request.json"
    payload_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    record_evidence(
        "inputs", {"prompt": _prompt_preview(payload["prompt"]), "request": payload_path}
    )
    record_evidence(
        "checkpoint",
        {
            "hf_id": manifest["hf_id"],
            "hf_revision": manifest["hf_revision"],
            "precision": manifest["precision"],
        },
    )

    output_path = tmp_path / "native_logits.bin"
    bundle = request.getfixturevalue("bundles")(manifest)
    metadata = _native(bundle, payload_path, output_path)
    positions = payload["prediction_positions"]
    assert metadata["vocabulary_id"] == manifest["hf_id"]
    assert metadata["positions"] == [[i, payload["token_ids"][i]] for i in positions]
    shape = (len(positions), _VOCABULARY)
    assert (metadata["rows"], metadata["columns"]) == shape
    native = np.fromfile(output_path, dtype=np.float32).reshape(shape)
    reference = _reference(model_dir, payload)
    assert reference.shape == native.shape
    assert np.isfinite(native).all() and np.isfinite(reference).all()

    native_path, reference_path = (tmp_path / name for name in ("native.npy", "reference.npy"))
    np.save(native_path, native)
    np.save(reference_path, reference)
    record_evidence("native", {**_describe_predictions(tokenizer, native), "logits": native_path})
    record_evidence(
        "reference", {**_describe_predictions(tokenizer, reference), "logits": reference_path}
    )
    worst = float(np.max(np.abs(native - reference)))
    disagreements = int(np.count_nonzero(native.argmax(1) != reference.argmax(1)))
    cosine = float(np.min(
        np.sum(native * reference, axis=1)
        / (np.linalg.norm(native, axis=1) * np.linalg.norm(reference, axis=1))
    ))
    expected_log = reference - _logsumexp(reference)
    divergence = float(np.max(np.sum(
        np.exp(expected_log) * (expected_log - (native - _logsumexp(native))), axis=1
    )))
    atol = case.get("logit_atol", _LOGIT_ATOL)
    checks = [
        ("logits", "Maximum absolute logit difference", worst, "<=", atol),
        ("argmax", "Prediction positions with a different top token", disagreements, "==", 0),
    ]
    # FP8 cases bound the row cosine and the KL divergence instead of the logit error.
    if "min_cosine" in case:
        checks = [
            ("cosine", "Minimum logit-row cosine", cosine, ">=", case["min_cosine"]),
            ("kl", "Maximum row KL divergence", divergence, "<=", case["max_kl"]),
            checks[1],
        ]
    record_evidence(
        "reference_comparison",
        {
            "label": "BigBirdForPreTraining prediction logits",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": [
                {
                    "name": name, "label": label, "scope": "independent_reference",
                    "actual": actual, "operator": op, "expected": expected,
                    "passed": _passed(actual, op, expected),
                }
                for name, label, actual, op, expected in checks
            ],
        },
    )
    print(
        f"BigBird {case_name}: max_abs={worst:.6g}, min_cosine={cosine:.6f}, "
        f"max_kl={divergence:.6g}, top-token changes={disagreements}"
    )
    failed = [name for name, _, actual, op, expected in checks if not _passed(actual, op, expected)]
    assert not failed, f"{case_name} failed {failed}"


def _passed(actual, op, expected):
    return {"<=": actual <= expected, ">=": actual >= expected, "==": actual == expected}[op]


def _logsumexp(rows):
    peak = rows.max(axis=1, keepdims=True)
    return peak + np.log(np.sum(np.exp(rows - peak), axis=1, keepdims=True))
