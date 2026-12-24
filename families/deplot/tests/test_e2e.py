# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned Deplot checkpoint -> TensorRT bundle -> native Task -> image-conditioned text.

Oracles: a case without ``logit_margin`` (FP32 bundle) must generate exactly the FP32
Transformers model's greedy tokens and text. A case with ``logit_margin`` (16-bit and FP8
bundles, whose rounding can flip a near tie) passes when every generated token is within
that margin of the FP32 model's largest logit given the same chart and the bundle's own
earlier tokens, and the generated table still holds the chart values.
"""

from decimal import Decimal, InvalidOperation
import json
import os
from pathlib import Path
import subprocess

import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_stage, record_evidence

ROOT = Path(__file__).parent
MANIFESTS = {
    manifest["name"]: manifest
    for manifest in (
        json.loads(path.read_text()) for path in sorted((ROOT / "manifests").glob("*.json"))
    )
}
# Every manifest builds the same pinned checkpoint, at its own precision.
assert len({(m["hf_id"], m["hf_revision"]) for m in MANIFESTS.values()}) == 1
MANIFEST = MANIFESTS["deplot"]
OWNER = {case["name"]: m for m in MANIFESTS.values() for case in m["testcases"]}


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    model_filters = set()
    for value in metafunc.config.getoption("--e2e-model"):
        model_filters.update(value.split(","))
    models_file = metafunc.config.getoption("--e2e-models-file")
    if models_file:
        model_filters.update(Path(models_file).read_text().splitlines())
    case_filters = set()
    for value in metafunc.config.getoption("--e2e-testcase"):
        case_filters.update(value.split(","))
    enabled = bool(model_filters or case_filters)
    parameters = []
    for case_name, manifest in OWNER.items():
        if model_filters and not model_filters.intersection(
            {"deplot", manifest["name"], case_name}
        ):
            continue
        if case_filters and case_name not in case_filters:
            continue
        marks = [] if enabled else [pytest.mark.skip(reason="select Deplot E2E explicitly")]
        parameters.append(pytest.param(case_name, marks=marks))
    metafunc.parametrize("case_name", parameters)


def _checkpoint():
    path = os.environ.get("TRTMC_DEPLOT_MODEL_DIR")
    if path:
        root = Path(path)
        return root, {"model_dir": str(root), "source": "local_override"}
    from huggingface_hub import snapshot_download

    repo_id, revision = MANIFEST["hf_id"], MANIFEST["hf_revision"]
    root = Path(snapshot_download(repo_id=repo_id, revision=revision, local_files_only=True))
    return root, {
        "model_dir": str(root),
        "source": "hub_snapshot",
        "hf_id": repo_id,
        "hf_revision": revision,
    }


def _charts(case):
    from PIL import Image, ImageDraw, ImageFont

    from families.deplot.model import font_path

    # The basic layout drew the committed fixture; Raqm, when installed, places glyphs differently.
    font = ImageFont.truetype(font_path(), 20, layout_engine=ImageFont.Layout.BASIC)
    images = []
    for (height, width), values in zip(case["image_sizes"], case["values"]):
        image = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(image)
        left, right, top, bottom = 80, width - 30, 70, height - 60
        draw.line([(left, top), (left, bottom), (right, bottom)], fill="black", width=3)
        for tick in [0, 10, 20, 30]:
            y = bottom - int((bottom - top) * tick / 30)
            draw.text((left - 35, y - 10), str(tick), font=font, fill="black")
            draw.line([(left - 4, y), (left, y)], fill="black", width=2)
        centers = [left + (right - left) // 3, left + 2 * (right - left) // 3]
        for label, value, center in zip(["A", "B"], values, centers):
            y = bottom - int((bottom - top) * value / 30)
            draw.rectangle((center - 40, y, center + 40, bottom - 2), fill=(45, 105, 180))
            draw.text((center - 8, bottom + 10), label, font=font, fill="black")
        draw.text((width // 2 - 30, 20), "Sales", font=font, fill="black")
        images.append(image)
    return [*images, images[0]]


def _preprocessing(root, images, native_build, tmp_path, tolerance):
    import numpy as np
    from huggingface_hub import hf_hub_download
    from transformers import AutoProcessor

    from families.deplot.model import DEFAULT_PROMPT, font_path, header_image

    (font_snapshot,) = MANIFEST["hf_dependencies"]
    reference_font = hf_hub_download(filename="Arial.TTF", local_files_only=True, **font_snapshot)
    assert Path(font_path()).resolve() == Path(reference_font).resolve()
    processor = AutoProcessor.from_pretrained(root, trust_remote_code=False, use_fast=False)
    header = header_image()
    header_path = tmp_path / "header.rgb"
    header.tofile(header_path)
    inputs, requests = [], []
    for index, image in enumerate(images):
        path = tmp_path / f"image{index}.f32"
        pixels = np.asarray(image).astype(np.float32)
        if index == 1:
            # Exercise the upstream float-to-byte conversion at half-step values.
            pixels = np.minimum(pixels + 0.5, 255)
        pixels /= 255
        pixels.tofile(path)
        expected = processor.image_processor.preprocess(
            images=pixels if index == 1 else image,
            header_text=DEFAULT_PROMPT,
            font_path=reference_font,
            return_tensors="pt",
        )
        prefix = tmp_path / f"preprocessing{index}"
        command = [
            str(native_build / "deplot_preprocess"),
            str(header_path),
            str(header.shape[0]),
            str(header.shape[1]),
            str(path),
            str(image.height),
            str(image.width),
            str(prefix),
            str(processor.image_processor.max_patches),
        ]
        record_evidence("commands", {"argv": command})
        subprocess.run(command, check=True, capture_output=True, text=True, timeout=60)
        native = np.fromfile(str(prefix) + ".patches", dtype=np.float32).reshape(
            expected.flattened_patches.shape
        )
        native_mask = np.fromfile(str(prefix) + ".mask", dtype=np.float32).reshape(
            expected.attention_mask.shape
        )
        np.testing.assert_allclose(
            native, expected.flattened_patches.numpy(), atol=tolerance, rtol=0
        )
        np.testing.assert_array_equal(native_mask, expected.attention_mask.numpy())
        inputs.append(expected)
        requests.append(
            {
                "pixels": str(path),
                "height": image.height,
                "width": image.width,
                "prompt": DEFAULT_PROMPT if index < len(images) - 1 else "",
            }
        )
    return processor, inputs, requests


def _greedy_gaps(root, inputs, outputs):
    """Largest FP32 logit minus the logit of each generated token, given its own prefix."""
    import torch
    from transformers import Pix2StructForConditionalGeneration

    torch.backends.cuda.matmul.allow_tf32 = False
    model = (
        Pix2StructForConditionalGeneration.from_pretrained(
            root, dtype=torch.float32, trust_remote_code=False
        )
        .cuda()
        .eval()
    )
    gaps = []
    for values, output in zip(inputs, outputs, strict=True):
        tokens = output["token_ids"]
        prefix = torch.tensor([[model.config.decoder_start_token_id, *tokens[:-1]]], device="cuda")
        with torch.inference_mode():
            logits = model(**values.to("cuda"), decoder_input_ids=prefix).logits[0].float()
        chosen = logits[torch.arange(len(tokens)), torch.tensor(tokens, device="cuda")]
        gaps.append((logits.max(-1).values - chosen).tolist())
    del model
    torch.cuda.empty_cache()
    return gaps


def _reference(root, processor, inputs, limit):
    import torch
    from transformers import Pix2StructForConditionalGeneration

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = (
        Pix2StructForConditionalGeneration.from_pretrained(
            root, dtype=torch.float32, trust_remote_code=False
        )
        .cuda()
        .eval()
    )
    results = []
    for values in inputs:
        with torch.inference_mode():
            output = model.generate(
                **values.to("cuda"), max_new_tokens=limit, do_sample=False, num_beams=1
            )
        assert output[0, 0].item() == model.config.decoder_start_token_id
        tokens = output[0].tolist()[1:]
        results.append(
            {
                "token_ids": tokens,
                "text": processor.tokenizer.decode(
                    tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
                ),
            }
        )
    del model, output
    torch.cuda.empty_cache()
    return results


def _numeric_rows(text):
    rows = {}
    for line in text.replace("<0x0A>", "\n").splitlines():
        columns = [column.strip() for column in line.split("|")]
        if len(columns) != 2 or not columns[0]:
            continue
        try:
            value = Decimal(columns[1])
        except InvalidOperation:
            continue
        if value.is_finite():
            rows.setdefault(columns[0], set()).add(value)
    return rows


def test_official_checkpoint_e2e(case_name, tmp_path):
    manifest = OWNER[case_name]
    case = next(item for item in manifest["testcases"] if item["name"] == case_name)
    from families.deplot.tests.graph_check import check_graph

    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime)).resolve()
    binary = Path(os.environ.get("TRTMC_BINARY", native_build / "trtmc")).resolve()
    assert binary.is_file(), f"build trtmc or set TRTMC_BINARY to the CLI executable: {binary}"
    assert case["reference_precision"] == "fp32"
    check_graph()
    root, checkpoint_evidence = _checkpoint()
    assert resolve_family(load_model_metadata(root))[0] == manifest["family"]
    helper_build = ["cmake", "--build", str(native_build), "--target", "test_deplot_sdk_cpp", "deplot_preprocess"]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": helper_build})
        subprocess.run(helper_build, check=True, timeout=1800)
    consumer = native_build / "test_deplot_sdk_cpp"
    assert consumer.is_file() and (native_build / "deplot_preprocess").is_file()
    images = _charts(case)
    record_evidence("inputs", {"manifest": manifest, "case": case})
    record_evidence("checkpoint", checkpoint_evidence)
    with evidence_stage("preprocessing"):
        processor, inputs, requests = _preprocessing(
            root, images, native_build, tmp_path, case["patch_atol"]
        )
    with evidence_stage("reference"):
        expected = _reference(root, processor, inputs, case["max_new_tokens"])
    for reference, rows in zip(expected[:2], case["expected_rows"], strict=True):
        actual_rows = _numeric_rows(reference["text"])
        for row in rows:
            label, value = (part.strip() for part in row.split("|"))
            assert actual_rows.get(label) == {Decimal(value)}, reference["text"]
    assert expected[0]["token_ids"] != expected[1]["token_ids"], (
        "reference must respond to the chart values"
    )
    record_evidence("reference", expected)
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                root,
                bundle,
                manifest["family"],
                manifest["task"],
                manifest["precision"],
                max_sequence_length=manifest["max_sequence_length"],
                tensor_parallel_size=manifest["tensor_parallel_size"],
                quantization=manifest.get("quantization"),
            )
        )
    for request in requests:
        request["max_new_tokens"] = case["max_new_tokens"]
    path = tmp_path / "requests.json"
    path.write_text(json.dumps(requests))
    command = [str(consumer), str(bundle), str(runtime), str(path)]
    record_evidence("commands", {"argv": command})
    with evidence_stage("native"):
        completed = subprocess.run(command, check=True, capture_output=True, text=True, timeout=600)
        actual = json.loads(completed.stdout.strip().splitlines()[-1])
    record_evidence("native", actual)
    with evidence_stage("compare"):
        assert actual[0] == actual[-1]
        if "logit_margin" in case:
            _check_near_greedy(root, inputs, actual, case)
            expected = actual
        else:
            assert actual == expected

    # The ordinary CLI and benchmark use the first, repository-generated sales chart.
    from PIL import Image
    fixture = ROOT / case["test_image"]
    with Image.open(fixture) as chart:
        assert chart.convert("RGB").tobytes() == images[0].tobytes()
    command = [str(binary), "run", str(bundle), "--runtime-root", str(runtime),
               "--image", str(fixture), "--prompt", case["test_prompt"],
               "--max-new-tokens", str(case["max_new_tokens"])]
    with evidence_stage("cli"):
        cli = subprocess.run(command, check=True, capture_output=True, text=True, timeout=180)
        output = json.loads(cli.stdout.strip().splitlines()[-1])
        assert output["token_ids"] == expected[0]["token_ids"] and output["text"] == expected[0]["text"]
        record_evidence("commands", {"argv": command})


def _check_near_greedy(root, inputs, actual, case):
    gaps = _greedy_gaps(root, inputs[:2], actual[:2])
    largest = max(max(values) for values in gaps)
    record_evidence(
        "checks",
        {"largest_greedy_logit_gap": largest, "logit_margin": case["logit_margin"]},
    )
    print(f"{case['name']}: largest greedy logit gap {largest:.4g} (bound {case['logit_margin']})")
    assert largest <= case["logit_margin"], gaps
    for output, rows in zip(actual[:2], case["expected_rows"], strict=True):
        first = _first_values(output["text"])
        for row in rows:
            label, value = (part.strip() for part in row.split("|"))
            assert first.get(label) == Decimal(value), output["text"]


def _first_values(text):
    """Value of the first numeric row of every label (a near tie may change a repeated row)."""
    first = {}
    for line in text.replace("<0x0A>", "\n").splitlines():
        columns = [column.strip() for column in line.split("|")]
        if len(columns) != 2 or not columns[0] or columns[0] in first:
            continue
        try:
            value = Decimal(columns[1])
        except InvalidOperation:
            continue
        if value.is_finite():
            first[columns[0]] = value
    return first
