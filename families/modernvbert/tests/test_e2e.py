# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned-checkpoint SDK CLI tests for V-SPLADE document and query embeddings."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence

MANIFEST = json.loads(
    (Path(__file__).parent / "manifests" / "v-splade-quality.json").read_text(encoding="utf-8")
)


DOCUMENT_COSINE_MIN = 0.998
DOCUMENT_RELATIVE_L2_MAX = 0.05

CASES = {case["name"]: case for case in MANIFEST["testcases"]}


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config

    def split_filters(items):
        return {part.strip() for item in items for part in item.split(",") if part.strip()}

    family_filters = split_filters(config.getoption("--e2e-model") or ())
    selector_file = config.getoption("--e2e-models-file")
    if selector_file:
        lines = Path(selector_file).read_text(encoding="utf-8").splitlines()
        family_filters.update(
            split_filters(line for line in lines if not line.lstrip().startswith("#"))
        )
    case_filters = split_filters(config.getoption("--e2e-testcase") or ())
    enabled = bool(family_filters or case_filters)
    cases = []
    for case in MANIFEST["testcases"]:
        aliases = {MANIFEST["family"], MANIFEST["name"], case["name"]}
        if family_filters and not aliases.intersection(family_filters):
            continue
        if case_filters and case["name"] not in case_filters:
            continue
        marks = () if enabled else (pytest.mark.skip(reason="select an explicit E2E case"),)
        cases.append(pytest.param(case["name"], marks=marks))
    all_aliases = {
        MANIFEST["family"],
        MANIFEST["name"],
        *(case["name"] for case in MANIFEST["testcases"]),
    }
    if all_aliases.intersection(family_filters) and not cases:
        raise pytest.UsageError("ModernVBERT was selected but no testcase matched the filters")
    metafunc.parametrize("case_name", cases)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    from huggingface_hub import snapshot_download

    from .reference import Reference

    model_dir = Path(
        snapshot_download(
            MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )
    bundle = tmp_path_factory.mktemp("bundle") / MANIFEST["bundle"]
    build(
        BuildRequest(
            model_dir=model_dir,
            output_path=bundle,
            family=MANIFEST["family"],
            task=MANIFEST["task"],
            precision=MANIFEST["precision"],
            tensor_parallel_size=MANIFEST["tensor_parallel_size"],
        )
    )
    return bundle, Reference(model_dir), model_dir


@pytest.fixture(scope="module")
def host_check():
    build_dir = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    name = "test_modernvbert_host"
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--parallel", "2", "--target", name],
        check=True,
        timeout=600,
    )
    return build_dir / name


def _run_native(command, *, timeout, input=None):
    result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, input=input)
    assert result.returncode == 0, (
        f"{command[0]} returned {result.returncode}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
    return result


def _host_json(binary, model_dir, **data):
    result = _run_native(
        [str(binary)],
        timeout=60,
        input=json.dumps({"tokenizer": str(model_dir / "tokenizer.json"), **data}),
    )
    return json.loads(result.stdout)


def _check_image_preprocessing(binary, model_dir, directory, processor, image, caption):
    source, output = directory / "source.f32", directory / "tiles.f32"
    (np.asarray(image, dtype=np.float32) / 255).astype("<f4").tofile(source)
    actual = _host_json(
        binary,
        model_dir,
        source=str(source),
        output=str(output),
        height=image.height,
        width=image.width,
        caption=caption,
    )
    prompt = f"User:<image>{caption}<end_of_utterance>\nAssistant:"
    expected = processor(text=prompt, images=image, return_tensors="np")
    expected_pixels = expected["pixel_values"][0]
    assert actual["ids"] == expected["input_ids"][0].tolist()
    assert actual["tiles"] == expected_pixels.shape[0]
    actual_pixels = np.fromfile(output, dtype="<f4").reshape(expected_pixels.shape)
    np.testing.assert_allclose(actual_pixels, expected_pixels, rtol=0, atol=2e-7)


def _run_json(bundle, task, options):
    binary = Path(os.environ["TRTMC_BINARY"])
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    command = [
        str(binary),
        "embed",
        str(bundle),
        "--runtime-root",
        str(runtime),
        "--task",
        task,
        *options,
    ]
    result = _run_native(command, timeout=300)
    payloads = []
    for line in result.stdout.splitlines():
        start = line.find("{")
        if start >= 0:
            try:
                payloads.append(json.loads(line[start:]))
            except json.JSONDecodeError:
                continue
    assert len(payloads) == 1, (
        f"Expected one V-SPLADE result, got {len(payloads)}\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
    return payloads[0]


def _check_cli_image_limit(bundle, tmp_path):
    oversized = tmp_path / "oversized-page.png"
    Image.new("1", (8193, 4096), 1).save(oversized)
    with pytest.raises(AssertionError, match="exceeds the decoded pixel limit"):
        _run_json(bundle, "image_to_embedding", ["--image", str(oversized)])


def _page(path, portrait):
    image = Image.new("RGB", (754, 2300) if portrait else (512, 640), "white")
    draw = ImageDraw.Draw(image)
    draw.text((24, 80), "RECORDS OFFICE", fill="black", font_size=42)
    draw.text((24, 160), "SEND SIGNED FORMS", fill="black", font_size=35)
    if portrait:
        # The tall page enters Pillow's vertical-first Lanczos path.
        pattern = np.random.default_rng(618).integers(0, 256, (42, 320, 3), dtype=np.uint8)
        image.paste(Image.fromarray(pattern), (28, 255))
    image.save(path)
    return path


def _top_words(weights, tokenizer):
    order = np.argsort(weights)[-12:][::-1]
    tokens = tokenizer.convert_ids_to_tokens(order.tolist())
    return "\n".join(
        f"{token.replace('Ġ', ' ').strip()}: {weights[index]:.4f}"
        for index, token in zip(order, tokens, strict=True)
        if weights[index] > 0
    )


@pytest.mark.gpu
@pytest.mark.trt
def test_e2e(case_name, checkpoint, host_check, tmp_path):
    case = CASES[case_name]
    bundle, ref, model_dir = checkpoint
    mode = case["mode"]
    inputs = {}
    if mode in {"image", "caption"}:
        if mode == "image":
            _check_cli_image_limit(bundle, tmp_path)
        path = _page(tmp_path / "records-page.png", portrait=mode == "caption")
        inputs["image"] = path
        caption = "Archive services" if mode == "caption" else ""
        task = "image_text_to_embedding" if caption else "image_to_embedding"
        args = ["--image", str(path)]
        if caption:
            inputs["text"] = caption
            args.extend(["--text", caption])
        with Image.open(path) as image:
            _check_image_preprocessing(
                host_check, model_dir, tmp_path, ref.processor, image, caption
            )
            reference = ref.document(caption, image)
            if mode == "image":
                wrong_pooling = ref.document(caption, image, perturb="mean_pool")
                norm = np.linalg.norm(reference)
                wrong_relative_l2 = np.linalg.norm(wrong_pooling - reference) / norm
                wrong_cosine = wrong_pooling @ reference / (np.linalg.norm(wrong_pooling) * norm)
                assert wrong_relative_l2 > DOCUMENT_RELATIVE_L2_MAX
                assert wrong_cosine < DOCUMENT_COSINE_MIN
    else:
        query = mode == "query"
        text = "records records office" if query else "Send signed forms to the records office."
        inputs["query" if query else "text"] = text
        args = ["--text", text, "--role", "query" if query else "document"]
        task = "text_to_embedding"
        stress = [
            text,
            "send   signed\n\nforms",
            "cafe\u0301",
            "café",
            "A١\u2003🙂",
            "  [SEP]  <image>",
        ]
        if query:
            assert _host_json(host_check, model_dir, check_invalid_inputs=True) is True
        expected = ref.processor.tokenizer(stress)["input_ids"]
        assert _host_json(host_check, model_dir, texts=stress) == expected
        reference = ref.query(text) if query else ref.document(text)

    native_payload = _run_json(bundle, task, args)
    native = np.array(native_payload["values"], dtype=np.float32)
    assert native_payload["normalization"] == "none"
    assert native_payload["pooling"] == ("sum" if mode == "query" else "splade_max")
    assert native.shape == reference.shape == (50368,)
    assert np.isfinite(native).all() and np.all(native >= 0)
    assert np.all(native[50280:50285] == 0)
    assert np.count_nonzero(native) and np.count_nonzero(reference)
    tokenizer = ref.processor.tokenizer
    record_evidence("inputs", inputs)
    record_evidence("native", {"values": native, "text": _top_words(native, tokenizer)})
    record_evidence("reference", {"values": reference, "text": _top_words(reference, tokenizer)})
    if mode == "query":
        metrics = [
            (
                "max_abs",
                "Maximum absolute error",
                float(np.max(np.abs(native - reference))),
                "<=",
                1e-6,
            )
        ]
    else:
        # Native BF16 GEMMs on B200 and B300 versus FP32: cosine >= 0.99975 and
        # relative L2 <= 0.0231 across the three document requests.
        cosine = float(native @ reference / (np.linalg.norm(native) * np.linalg.norm(reference)))
        relative_l2 = float(np.linalg.norm(native - reference) / np.linalg.norm(reference))
        metrics = [
            ("cosine", "Cosine similarity", cosine, ">=", DOCUMENT_COSINE_MIN),
            ("relative_l2", "Relative L2 error", relative_l2, "<=", DOCUMENT_RELATIVE_L2_MAX),
        ]
    native_path, reference_path = tmp_path / "native.npy", tmp_path / "reference.npy"
    np.save(native_path, native)
    np.save(reference_path, reference)
    checks = []
    for name, label, actual, operator, expected in metrics:
        passed = actual >= expected if operator == ">=" else actual <= expected
        checks.append(
            {
                "name": name,
                "label": label,
                "scope": "independent_reference",
                "actual": actual,
                "operator": operator,
                "expected": expected,
                "passed": passed,
            }
        )
    record_evidence(
        "reference_comparison",
        {
            "label": "Vocabulary weights",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": checks,
        },
    )
    assert all(check["passed"] for check in checks), checks
