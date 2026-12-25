# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Document geometry, token provenance, and hidden-state parity for the pinned checkpoint."""

import json
import os
import subprocess
from functools import cache
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence

FAMILY = "lilt"
MANIFESTS = {
    path.name: json.loads(path.read_text())
    for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
}
CASES = {
    case["name"]: (source, case)
    for source, manifest in MANIFESTS.items()
    for case in manifest["testcases"]
}
# Every manifest uses one checkpoint and one sequence profile.
_SOURCES = {
    (manifest["hf_id"], manifest["hf_revision"], manifest["max_sequence_length"])
    for manifest in MANIFESTS.values()
}
assert len(_SOURCES) == 1, _SOURCES
((HF_ID, HF_REVISION, LENGTH),) = _SOURCES
NAMES = {manifest["name"] for manifest in MANIFESTS.values()}


def _selections(config):
    models = set()
    for item in config.getoption("--e2e-model") or []:
        models.update(part.strip() for part in item.split(",") if part.strip())
    model_file = config.getoption("--e2e-models-file")
    if model_file:
        models.update(
            line
            for entry in Path(model_file).read_text().splitlines()
            if (line := entry.strip()) and not line.startswith("#")
        )
    cases = {
        part.strip()
        for item in config.getoption("--e2e-testcase") or []
        for part in item.split(",")
        if part.strip()
    }
    return models, cases


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    models, cases = _selections(metafunc.config)
    selected = [
        name
        for name in CASES
        if (not models or models & {FAMILY, MANIFESTS[CASES[name][0]]["name"], name})
        and (not cases or name in cases)
    ]
    if models & {FAMILY, *NAMES, *CASES} and not selected:
        raise pytest.UsageError("LiLT selectors matched no case")
    if not models and not cases:
        selected = [
            pytest.param(name, marks=pytest.mark.skip(reason="select an E2E case"))
            for name in CASES
        ]
    if cases and not models and not selected:
        selected = [None]
    metafunc.parametrize("case_name", selected)


def _skip_other_family(request):
    _, cases = _selections(request.config)
    collected = {
        item.callspec.params.get("case_name")
        for item in request.session.items
        if hasattr(item, "callspec") and "e2e" in item.name
    }
    unknown = cases - collected
    if unknown:
        pytest.fail(f"Unknown E2E cases: {sorted(unknown)}")
    pytest.skip("Selected E2E cases belong to another family")


def _required_path(value, label):
    assert value, f"selected LiLT E2E requires {label}"
    path = Path(value)
    assert path.exists(), f"selected LiLT E2E {label} does not exist: {path}"
    return path


@cache
def _binary(name):
    build_dir = _required_path(os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR")
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--parallel", "2", "--target", name],
        check=True,
        timeout=600,
    )
    return _required_path(build_dir / name, name)


def _invoke(command, payload):
    completed = subprocess.run(
        [str(item) for item in command],
        input=json.dumps(payload, ensure_ascii=False),
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    assert completed.returncode == 0, completed.stderr + completed.stdout
    return json.loads(completed.stdout.splitlines()[-1])


@pytest.fixture(scope="module")
def engine_and_reference(tmp_path_factory):
    import torch
    from huggingface_hub import snapshot_download
    from tokenizers import Tokenizer
    from transformers import LiltModel

    assert torch.cuda.is_available(), "selected LiLT E2E requires CUDA"
    runtime = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    assert (runtime / "libtrtmc_backend_trt.so").is_file()
    assert (runtime / "libtrtmc_model_lilt.so").is_file()
    directory = Path(snapshot_download(repo_id=HF_ID, revision=HF_REVISION, local_files_only=True))
    bundles = {}

    def bundle(source):
        """Build the bundle of one manifest once per session."""
        if source not in bundles:
            manifest = MANIFESTS[source]
            path = tmp_path_factory.mktemp("lilt-engine") / manifest["bundle"]
            build(
                BuildRequest(
                    model_dir=directory,
                    output_path=path,
                    family=FAMILY,
                    task=manifest["task"],
                    precision=manifest["precision"],
                    max_sequence_length=LENGTH,
                    tensor_parallel_size=manifest["tensor_parallel_size"],
                    quantization=manifest.get("quantization"),
                )
            )
            bundles[source] = path
        return bundles[source]

    model = LiltModel.from_pretrained(
        directory, local_files_only=True, use_safetensors=True, add_pooling_layer=False
    ).eval()
    tokenizer_path = directory / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    return bundle, runtime, model, tokenizer_path, tokenizer


def draw_document(kind, path):
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (520, 260), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=25)
    if kind == "invoice":
        entries = [
            ("INVOICE", 28, 20),
            ("Cafe", 30, 89),
            ("SKU-123", 240, 89),
            ("Total", 30, 170),
            ("$42.00", 380, 170),
        ]
    else:
        assert kind == "packing-slip"
        entries = [
            ("PACKING", 24, 25),
            ("SLIP", 170, 25),
            ("P.O.", 24, 96),
            ("BX-307", 350, 96),
            ("Zurich", 24, 182),
            ("6", 438, 182),
        ]
    words = []
    for word, x, y in entries:
        draw.text((x, y), word, fill="black", font=font)
        words.append({"text": word, "box": list(draw.textbbox((x, y), word, font=font))})
    image.save(path)
    return image.size, words


def reference_inputs(tokenizer, words, width, height, length):
    encoding = tokenizer.encode([word["text"] for word in words], is_pretokenized=True)
    encoding.pad(length, pad_id=1, pad_token="<pad>")
    assert len(encoding.ids) == length
    boxes, indices = [], []
    for active, word in zip(encoding.attention_mask, encoding.word_ids, strict=True):
        indices.append(word if word is not None else (-1 if active else -2))
        box = words[word]["box"] if word is not None else (0, 0, 0, 0)
        boxes.append(
            [
                int(1000 * value / (width if axis % 2 == 0 else height))
                for axis, value in enumerate(box)
            ]
        )
    positions = np.asarray(encoding.ids) != 1
    layout = [value for x0, y0, x1, y1 in boxes for value in (x0, y0, x1, y1, y1 - y0, x1 - x0)]
    return (
        encoding.ids,
        encoding.attention_mask,
        boxes,
        indices,
        ((positions.cumsum() * positions + 1).tolist()),
        layout,
    )


def _assert_tokenizer_parity(tokenizer_path, tokenizer, vocab, words, width, height):
    ids, mask, boxes, indices, positions, layout = reference_inputs(
        tokenizer, words, width, height, LENGTH
    )
    actual = _invoke(
        [_binary("test_lilt_tokenizer"), tokenizer_path, vocab],
        {"width": width, "height": height, "words": words, "length": LENGTH},
    )
    assert actual == dict(
        ids=ids, mask=mask, positions=positions, layout=layout, word_indices=indices
    )
    return ids, mask, boxes, indices


def _assert_tokenizer_edge_cases(tokenizer_path, tokenizer, vocab):
    word_box = [2, 5, 80, 95]
    words = [
        {"text": word, "box": word_box}
        for word in ("Café", "a \x85b", "a \vb", "a\xa0b", "a\u3000b", "x  <mask>Y", "𝒳Ⅵ", "<s>")
    ]
    full_page = [{"text": "a", "box": word_box}] * (LENGTH - 2)
    _assert_tokenizer_parity(tokenizer_path, tokenizer, vocab, words, 100, 100)
    _, full_mask, _, _ = _assert_tokenizer_parity(
        tokenizer_path, tokenizer, vocab, full_page, 100, 100
    )
    assert full_mask == [1] * LENGTH
    # The pinned tokenizer maps "a-" to two tokens.
    multi_token = {"text": "a-", "box": word_box}
    full_with_subwords = [*full_page[:-2], multi_token]
    _, subword_mask, _, subword_indices = _assert_tokenizer_parity(
        tokenizer_path, tokenizer, vocab, full_with_subwords, 100, 100
    )
    assert subword_mask == full_mask
    assert subword_indices[-3:] == [LENGTH - 4, LENGTH - 4, -1]
    commands = [_binary("test_lilt_tokenizer"), tokenizer_path, str(vocab)]
    for data, diagnostic in (
        ({"words": [*full_page, *full_page[:1]]}, "Invalid LiLT document or sequence length"),
        ({"words": [*full_page[:-1], multi_token]}, "LiLT words exceed the built sequence length"),
        ({"words": words[:1], "malformed_utf8": True}, "not valid UTF-8"),
    ):
        failed = subprocess.run(
            commands,
            input=json.dumps(dict(width=100, height=100, length=LENGTH, **data)),
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert failed.returncode == 1 and diagnostic in failed.stderr


def test_document_features_e2e(case_name, request, tmp_path):
    if case_name is None:
        _skip_other_family(request)

    import torch

    source, case = CASES[case_name]
    manifest = MANIFESTS[source]
    build_bundle, runtime, model, tokenizer_path, tokenizer = request.getfixturevalue(
        "engine_and_reference"
    )
    bundle = build_bundle(source)
    image = tmp_path / "document.png"
    (width, height), words = draw_document(case["document"], image)
    record_evidence("inputs", {"image": image, "words": words})
    record_evidence(
        "checkpoint",
        {
            "hf_id": HF_ID,
            "hf_revision": HF_REVISION,
            "precision": manifest["precision"],
            "quantization": manifest.get("quantization") or "none",
        },
    )
    ids, mask, boxes, word_indices = _assert_tokenizer_parity(
        tokenizer_path, tokenizer, model.config.vocab_size, words, width, height
    )
    if case["document"] == "invoice":
        _assert_tokenizer_edge_cases(tokenizer_path, tokenizer, model.config.vocab_size)

    with torch.inference_mode():
        reference = (
            model(
                input_ids=torch.tensor([ids]),
                attention_mask=torch.tensor([mask]),
                bbox=torch.tensor([boxes]),
            )
            .last_hidden_state[0]
            .numpy()
        )

    native_raw = tmp_path / "native.f32"
    metadata = _invoke(
        [_binary("test_lilt_runtime"), bundle, runtime],
        {"image": str(image), "words": words, "output": str(native_raw)},
    )
    expected_shape = (LENGTH, model.config.hidden_size)
    assert metadata == dict(
        rows=expected_shape[0],
        columns=expected_shape[1],
        source_words=len(words),
        tokens=[[token, word_indices[i], i] for i, token in enumerate(ids)],
    )
    native = np.fromfile(native_raw, dtype=np.float32).reshape(expected_shape)
    assert native.shape == reference.shape == expected_shape
    assert np.isfinite(native).all() and np.isfinite(reference).all()
    actual = native.astype(np.float64)
    expected = reference.astype(np.float64)
    norms = np.linalg.norm(actual, axis=1) * np.linalg.norm(expected, axis=1)
    assert (norms > 0).all()
    maximum = float(np.max(np.abs(actual - expected)))
    cosine = float(np.min(np.sum(actual * expected, axis=1) / norms))

    native_path, reference_path = tmp_path / "native.npy", tmp_path / "reference.npy"
    np.save(native_path, native, allow_pickle=False)
    np.save(reference_path, reference, allow_pickle=False)
    record_evidence("native", {"features": native, "tokens": metadata["tokens"]})
    record_evidence("reference", {"features": reference, "token_ids": ids})
    record_evidence(
        "reference_comparison",
        {
            "label": "Full document token features",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": [
                {
                    "name": key,
                    "label": label,
                    "scope": "independent_reference",
                    "actual": measured,
                    "operator": op,
                    "expected": case[key],
                    "passed": passed,
                }
                for key, label, measured, op, passed in (
                    (
                        "max_abs_error",
                        "Maximum absolute error",
                        maximum,
                        "<=",
                        maximum <= case["max_abs_error"],
                    ),
                    (
                        "min_cosine",
                        "Minimum token cosine",
                        cosine,
                        ">=",
                        cosine >= case["min_cosine"],
                    ),
                )
            ],
        },
    )
    print(f"{case_name}: maximum absolute error {maximum:.8g}, minimum cosine {cosine:.9f}")
    # Calibration: two 128-row documents on GB300 with TensorRT 11.4.0.106.
    # FP32 max error was 2.39e-5. Removing the key-padding mask raised the
    # errors to 7.71 and 4.93, with minimum cosines of 0.406 and 0.537.
    assert maximum <= case["max_abs_error"]
    assert cosine >= case["min_cosine"]
