# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare SDK scores with an independent PyTorch reference."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from tensorrt_model_connect import BuildRequest, build

from tools.e2e_evidence import evidence_stage, record_evidence
from tools.variant_coverage import covers_variant

ROOT = Path(__file__).resolve().parent
MANIFESTS = [json.loads(path.read_text()) for path in sorted((ROOT / "manifests").glob("*.json"))]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}
UNMATCHED = "<unmatched-videoprism-testcase>"
# On the two fixed scenes, the FP32 image check measured 3.21e-7 error.
# On the video, the former probability output is a negative control and
# differs from the raw-logit reference by 0.2744. The score limits allow
# FP32 backend rounding and reject normalization or ordered-score swaps.
# A case may set its own "max_abs_error" (the fp16 cases do).
MAX_ABSOLUTE_ERROR = {"text_image_to_relevance": 1e-4, "text_video_to_relevance": 2e-5}


def options(config, name):
    return {
        part.strip()
        for value in config.getoption(name) or ()
        for part in value.split(",")
        if part.strip()
    }


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    models = options(metafunc.config, "--e2e-model")
    cases = options(metafunc.config, "--e2e-testcase")
    models_file = metafunc.config.getoption("--e2e-models-file")
    if models_file:
        models.update(
            line
            for raw in Path(models_file).read_text().splitlines()
            if (line := raw.strip()) and not line.startswith("#")
        )
    selected = [
        name
        for name, (manifest, _) in CASES.items()
        if (not models or models & {name, manifest["name"], manifest["family"]})
        and (not cases or name in cases)
    ]
    if not models and not cases:
        selected = [
            pytest.param(
                name, marks=pytest.mark.skip(reason="select the VideoPrism E2E explicitly")
            )
            for name in selected
        ]
    elif (
        models & {"videoprism", *CASES, *(manifest["name"] for manifest in MANIFESTS)}
        and not selected
    ):
        raise pytest.UsageError(f"VideoPrism selection matches no testcase: {sorted(cases)}")
    if cases and not models and not selected:
        selected = [UNMATCHED]
    metafunc.parametrize("case_name", selected)


@pytest.fixture(scope="module")
def snapshot():
    from huggingface_hub import snapshot_download

    manifest = MANIFESTS[0]
    return Path(
        snapshot_download(
            repo_id=manifest["hf_id"],
            revision=manifest["hf_revision"],
            local_files_only=True,
            allow_patterns=[
                "config.json",
                "processor_config.json",
                "tokenizer.json",
                "model.safetensors",
            ],
        )
    )


@pytest.fixture(scope="module")
def reference(snapshot):
    from .reference import Reference

    return Reference(snapshot)


@pytest.fixture(scope="module")
def tokenizer_parity(snapshot, reference, tmp_path_factory):
    inputs = [
        "",
        "The car's windows",
        " Café \tNoe\u0308l ",
        "東京",
        "👩🏾‍🔬 🚗",
        "a<pad>b",
        "a car " * 100,
        "a" * 4096,
    ]
    native_build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    executable = native_build / "test_videoprism_tokenizer"
    subprocess.run(
        ["cmake", "--build", native_build, "--target", "test_videoprism_tokenizer"],
        check=True,
        timeout=300,
    )
    completed = subprocess.run(
        [executable, snapshot / "tokenizer.json", *inputs],
        capture_output=True,
        check=True,
        text=True,
        timeout=30,
    )
    for text, row in zip(inputs, completed.stdout.splitlines(), strict=True):
        expected = reference.tokenizer.encode(text)
        assert row.split() == [
            f"{token}:{mask}"
            for token, mask in zip(expected.ids, expected.attention_mask, strict=True)
        ]
    oversized = subprocess.run(
        [executable, snapshot / "tokenizer.json", "a" * 4097],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert oversized.returncode == 1
    assert "at most 4,096 bytes" in oversized.stderr
    _check_invalid_tokenizer(snapshot, executable, tmp_path_factory.mktemp("videoprism-tokenizer"))


def _check_invalid_tokenizer(snapshot, executable, directory):
    from families.videoprism.model import validate_tokenizer

    source = (snapshot / "tokenizer.json").read_bytes()
    for field, value, builder_error, native_error in (
        (
            "unk_id",
            2.5,
            "Invalid VideoPrism tokenizer metadata",
            "requires its 32,100-token Unigram model",
        ),
        ("pad_id", 0.0, "Invalid VideoPrism tokenizer metadata", "padding or token framing"),
        ("id", 2**32, "Invalid VideoPrism added token", "special token ID"),
        (
            "content",
            "extra-video-token",
            "Invalid VideoPrism added token",
            "Invalid VideoPrism special token",
        ),
        (
            "vocab",
            None,
            "Duplicate VideoPrism vocabulary piece",
            "duplicate VideoPrism vocabulary entry",
        ),
        (
            "precompiled_charsmap",
            "AAAAAA==",
            "Invalid VideoPrism Precompiled charsmap header",
            "Invalid Precompiled charsmap header",
        ),
    ):
        spec = json.loads(source)
        if field == "vocab":
            spec["model"]["vocab"][10][0] = spec["model"]["vocab"][11][0]
        elif field == "precompiled_charsmap":
            spec["normalizer"][field] = value
        elif field in ("id", "content"):
            spec["added_tokens"][0][field] = value
            if field == "content":
                spec["model"]["vocab"][0][0] = value
        else:
            section = "model" if field == "unk_id" else "padding"
            spec[section][field] = value
        payload = json.dumps(spec).encode()
        with pytest.raises(ValueError, match=builder_error):
            validate_tokenizer(payload)
        malformed = directory / f"{field}.json"
        malformed.write_bytes(payload)
        result = subprocess.run(
            [executable, malformed, "a car"], capture_output=True, text=True, timeout=30
        )
        assert result.returncode == 1
        assert native_error.lower() in result.stderr.lower()


def make_input(path, video):
    from PIL import Image, ImageSequence

    with Image.open(ROOT / "data/test_img.jpeg") as photo:
        y, x = (110, 328) if video else (0, 0)
        frames = [
            photo.crop((x + i, y + i, x + i + 288, y + i + 288)).convert("RGB")
            for i in range(16 if video else 1)
        ]
        if video:
            frames[0].save(path, save_all=True, append_images=frames[1:], duration=83, loop=0)
        else:
            frames[0].save(path)
    # Both engines consume the exact decoded RGB pixels of the reported file.
    with Image.open(path) as media:
        return np.stack([np.array(frame.convert("RGB")) for frame in ImageSequence.Iterator(media)])


def table(candidates, scores):
    return "\n".join(f"{text}: {score:.6f}" for text, score in zip(candidates, scores, strict=True))


@covers_variant(precision="fp32")
@covers_variant(precision="fp16")
def test_videoprism_e2e(case_name, request, tmp_path):
    if case_name == UNMATCHED:
        requested = options(request.config, "--e2e-testcase")
        collected = {
            getattr(getattr(item, "callspec", None), "params", {}).get("case_name")
            for item in request.session.items
            if "e2e" in (getattr(item, "originalname", None) or item.name)
        }
        if requested & collected:
            pytest.skip("Another collected family owns the selected E2E")
        pytest.fail(f"No collected E2E case matches {sorted(requested)}")
    snapshot = request.getfixturevalue("snapshot")
    reference = request.getfixturevalue("reference")
    request.getfixturevalue("tokenizer_parity")
    manifest, case = CASES[case_name]
    video = manifest["task"] == "text_video_to_relevance"
    path = tmp_path / "input.png"
    decoded = make_input(path, video)
    assert decoded.shape == (16 if video else 1, 288, 288, 3)
    candidates = case["candidates"]
    record_evidence(
        "checkpoint", {"hf_id": manifest["hf_id"], "hf_revision": manifest["hf_revision"]}
    )
    record_evidence(
        "inputs", {"image": path, "prompt": "\n".join(candidates), "frames": len(decoded)}
    )
    bundle = tmp_path / manifest["bundle"]
    native_root = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir=snapshot,
                output_path=bundle,
                family="videoprism",
                task=manifest["task"],
                precision=manifest["precision"],
                tensor_parallel_size=manifest["tensor_parallel_size"],
            )
        )
    with evidence_stage("native"):
        result = subprocess.run(
            [
                native_root / "test_videoprism_sdk_cpp",
                bundle,
                os.environ["TRTMC_RUNTIME_ROOT"],
                "video" if video else "image",
                *candidates,
            ],
            input=decoded.tobytes(),
            check=True,
            capture_output=True,
            timeout=180,
        )
        native = np.asarray([float(line) for line in result.stdout.splitlines()], dtype=np.float32)
    with evidence_stage("reference"):
        frames = decoded if video else np.repeat(decoded, 16, axis=0)
        expected = reference.scores(frames, candidates)

    assert native.shape == expected.shape == (len(candidates),)
    assert np.isfinite(native).all() and np.isfinite(expected).all()
    native_path = tmp_path / "native.npy"
    reference_path = tmp_path / "reference.npy"
    np.save(native_path, native, allow_pickle=False)
    np.save(reference_path, expected, allow_pickle=False)
    maximum = float(np.max(np.abs(native - expected)))
    limit = case.get("max_abs_error", MAX_ABSOLUTE_ERROR[manifest["task"]])
    native_top = int(native.argmax())
    reference_top = int(expected.argmax())
    matches = native_top == reference_top == case["expected_top"]
    record_evidence(
        "native", {"text": table(candidates, native), "top_class": candidates[native_top]}
    )
    record_evidence(
        "reference",
        {"reference_text": table(candidates, expected), "top_class": candidates[reference_top]},
    )
    record_evidence(
        "reference_comparison",
        {
            "label": "Ordered relevance scores",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": [
                {
                    "name": "max_abs_error",
                    "label": "Maximum absolute score error",
                    "operator": "<=",
                    "actual": maximum,
                    "expected": limit,
                    "passed": maximum <= limit,
                    "scope": "independent_reference",
                },
                {
                    "name": "expected_top",
                    "label": "Top candidate agrees with the reference and visible scene",
                    "actual": matches,
                    "operator": "==",
                    "expected": True,
                    "passed": matches,
                    "scope": "contract",
                },
            ],
        },
    )
    assert maximum <= limit
    assert matches, (native_top, reference_top, case["expected_top"])
