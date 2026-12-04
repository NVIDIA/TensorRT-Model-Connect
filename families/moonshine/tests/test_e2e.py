# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned Moonshine checkpoint -> TensorRT bundle -> native Task -> exact greedy tokens."""

import json
import os
from pathlib import Path
import subprocess

import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_stage, record_evidence

ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "manifests/moonshine-tiny.json").read_text())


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
    for case in MANIFEST["testcases"]:
        if model_filters and not model_filters.intersection({"moonshine", MANIFEST["name"], case["name"]}):
            continue
        if case_filters and case["name"] not in case_filters:
            continue
        marks = [] if enabled else [pytest.mark.skip(reason="select Moonshine E2E explicitly")]
        parameters.append(pytest.param(case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def _checkpoint():
    path = os.environ.get("TRTMC_MOONSHINE_MODEL_DIR")
    if path:
        return Path(path)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"],
                                  local_files_only=True))


def _audio():
    import soundfile as sf

    samples, rate = sf.read(ROOT / "data/speech.flac", dtype="float32")
    assert rate == 16000 and samples.ndim == 1
    assert len(samples) == 249734
    return [samples, samples[:len(samples) // 2], samples]



def _reference(model_dir, audio, limit):
    import torch
    from transformers import AutoFeatureExtractor, AutoTokenizer, MoonshineForConditionalGeneration
    from families.moonshine.model import MAX_SAMPLES

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    processor = AutoFeatureExtractor.from_pretrained(model_dir, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    model = MoonshineForConditionalGeneration.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="eager", trust_remote_code=False,
    ).cuda().eval()
    expected = []
    for samples in audio:
        inputs = processor(samples, sampling_rate=16000, return_tensors="pt",
                           padding="max_length", max_length=MAX_SAMPLES).to("cuda")
        with torch.inference_mode():
            output = model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=limit)
        ids = output[0, 1:].tolist()
        expected.append({"token_ids": ids, "text": tokenizer.decode(ids, skip_special_tokens=True,
                                                   clean_up_tokenization_spaces=False)})
    return expected


def test_official_checkpoint_e2e(case_name, tmp_path):
    case = next(item for item in MANIFEST["testcases"] if item["name"] == case_name)
    from families.moonshine.tests.math_check import check_math

    assert case["reference_precision"] == "fp32"
    model_dir = _checkpoint()
    check_math(model_dir)
    assert resolve_family(load_model_metadata(model_dir))[0] == "moonshine"
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime))
    helper_build = ["cmake", "--build", str(native_build), "--target", "moonshine_e2e"]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": helper_build})
        subprocess.run(helper_build, check=True, timeout=1800)
    consumer = native_build / "moonshine_e2e"
    assert consumer.is_file()
    audio = _audio()
    record_evidence("inputs", {"manifest": MANIFEST, "case": case})
    record_evidence("checkpoint", {"model_dir": str(model_dir), "hf_id": MANIFEST["hf_id"],
                                    "hf_revision": MANIFEST["hf_revision"]})
    with evidence_stage("reference"):
        expected = _reference(model_dir, audio, case["max_output_tokens"])
    assert expected[0]["token_ids"] != expected[1]["token_ids"], "reference must respond to its audio"
    record_evidence("reference", expected)
    bundle = tmp_path / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(model_dir, bundle, MANIFEST["family"], MANIFEST["task"],
                           MANIFEST["precision"], max_sequence_length=MANIFEST["max_sequence_length"],
                           tensor_parallel_size=MANIFEST["tensor_parallel_size"]))
    requests = []
    for index, samples in enumerate(audio):
        path = tmp_path / f"audio-{index}.f32"
        samples.tofile(path)
        requests.append({"audio": str(path), "max_output_tokens": case["max_output_tokens"]})
    path = tmp_path / "requests.json"
    path.write_text(json.dumps(requests))
    with evidence_stage("native"):
        command = [str(consumer), str(bundle), str(runtime), str(path)]
        result = subprocess.run(command, check=True, text=True, capture_output=True, timeout=600)
        record_evidence("commands", {"argv": command})
        actual = json.loads(result.stdout.strip().splitlines()[-1])
    record_evidence("native", actual)
    with evidence_stage("compare"):
        assert len(actual) == len(expected)
        for native, reference in zip(actual, expected):
            assert reference["token_ids"] and reference["text"].strip()
            assert native == reference
        assert actual[0] == actual[2]
