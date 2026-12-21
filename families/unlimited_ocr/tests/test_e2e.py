# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test global and tiled document OCR through the public native task."""

import json
import os
import re
import subprocess
from pathlib import Path

import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence


ROOT = Path(__file__).parent
MANIFESTS = [json.loads(path.read_text(encoding="utf-8"))
             for path in sorted((ROOT / "manifests").glob("*.json"))]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}
REGION = re.compile(
    r"\s*([a-z_]+)\s+\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]\s*(.*?)\s*", re.DOTALL,
)


def _selection(config, manifest, case):
    def names(option):
        return {name.strip() for group in config.getoption(option, default=[]) or ()
                for name in group.split(",") if name.strip()}

    models = names("--e2e-model")
    selected = names("--e2e-testcase")
    if file := config.getoption("--e2e-models-file", default=None):
        models.update(line.strip() for line in Path(file).read_text(encoding="utf-8").splitlines()
                      if line.strip() and not line.lstrip().startswith("#"))
    if models and not models.intersection((manifest["family"], manifest["name"], manifest["hf_id"], case)):
        pytest.skip("Unlimited-OCR is outside the requested model selection")
    if selected and case not in selected:
        pytest.skip("Unlimited-OCR is outside the requested case selection")
    if not models and not selected and os.environ.get("TRTMC_E2E") != "1":
        pytest.skip("select Unlimited-OCR explicitly")


def _region(text):
    match = REGION.fullmatch(text)
    assert match, text
    label, *coords, content = match.groups()
    box = [int(item) for item in coords]
    assert 0 <= box[0] < box[2] <= 1000 and 0 <= box[1] < box[3] <= 1000
    return label, box, content


def _iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1]),
    )
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.e2e
@pytest.mark.parametrize("case_name", sorted(CASES))
def test_official_checkpoint_e2e(request, tmp_path, case_name):
    manifest, case = CASES[case_name]
    _selection(request.config, manifest, case_name)
    import torch
    from huggingface_hub import snapshot_download
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    checkpoint = Path(snapshot_download(
        manifest["hf_id"], revision=manifest["hf_revision"],
        allow_patterns=["*.json", "chat_template.jinja", "model-*-of-*.safetensors"],
    ))
    assert checkpoint.name == manifest["hf_revision"]
    record_evidence("inputs", {"manifest": manifest, "case": case})
    record_evidence("checkpoint", {"hf_id": manifest["hf_id"], "revision": checkpoint.name})
    record_evidence("thresholds", {"exact_text": True, "exact_region_class": True,
                                   "minimum_box_iou": 0.98, "requires_eos": True})
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(
            checkpoint, bundle, manifest["family"], manifest["task"], manifest["precision"],
            tensor_parallel_size=manifest["tensor_parallel_size"],
            max_sequence_length=manifest["max_sequence_length"],
            quantization=manifest.get("quantization"),
        ))
    settings = {"local_files_only": True, "trust_remote_code": False}
    processor = AutoProcessor.from_pretrained(checkpoint, **settings)
    reference, loading = AutoModelForImageTextToText.from_pretrained(
        checkpoint, **settings, dtype=torch.float32, output_loading_info=True,
        attn_implementation="eager",
    )
    assert not any(loading.values()), loading
    reference.eval()
    reference_observations, native_observations, comparisons, commands = [], [], [], []
    for name, text in case["fixtures"].items():
        fixture = ROOT / "data" / name
        record_evidence(f"fixture_{fixture.stem}", {"image": fixture, "label": text})
        with Image.open(fixture) as image:
            inputs = processor.apply_chat_template(
                [{"role": "user", "content": [{"type": "image", "image": image.convert("RGB")},
                                               {"type": "text", "text": case["prompt"]}]}],
                add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
            )
        with evidence_stage(f"reference_{fixture.stem}"), torch.inference_mode():
            output = reference.generate(**inputs, do_sample=False, max_new_tokens=case["max_new_tokens"])
        reference_ids = output[0, inputs["input_ids"].shape[1]:].tolist()
        reference_text = processor.decode(reference_ids, skip_special_tokens=True)
        reference_observations.append({"fixture": name, "text": reference_text, "token_ids": reference_ids,
                                       "local_tiles": inputs["num_local_patches"][0]})
        command = [os.environ["TRTMC_BINARY"], "run", str(bundle), "--runtime-root",
                   os.environ["TRTMC_RUNTIME_ROOT"], "--image", str(fixture),
                   "--prompt", case["prompt"], "--set", f"max_new_tokens={case['max_new_tokens']}"]
        commands.append(command)
        with evidence_stage(f"native_{fixture.stem}"):
            result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=900)
        native = json.loads(result.stdout)
        native_observations.append({"fixture": name, **native, "stderr": result.stderr})

    record_evidence("commands", {"argv": commands})
    record_evidence("reference", reference_observations)
    record_evidence("native", native_observations)
    with evidence_stage("invalid_budget"):
        rejected = subprocess.run(
            [*commands[0][:-1], "max_new_tokens=9223372036854775807"],
            capture_output=True, text=True, timeout=900,
        )
        assert rejected.returncode != 0
        assert "prompt and generation exceed bundle capacity" in rejected.stderr
    with evidence_stage("compare"):
        assert {bool(item["local_tiles"]) for item in reference_observations} == {False, True}
        for native, expected in zip(native_observations, reference_observations, strict=True):
            ref_label, ref_box, ref_text = _region(expected["text"])
            actual_label, actual_box, actual_text = _region(native["text"])
            iou = _iou(actual_box, ref_box)
            comparisons.append({"fixture": native["fixture"], "box_iou": iou, "text": actual_text})
            assert actual_text == ref_text == case["fixtures"][native["fixture"]]
            assert actual_label == ref_label
            assert iou >= 0.98, (actual_box, ref_box)
            assert native["token_ids"][-1] == expected["token_ids"][-1] == reference.generation_config.eos_token_id
    record_evidence("comparison", comparisons)
