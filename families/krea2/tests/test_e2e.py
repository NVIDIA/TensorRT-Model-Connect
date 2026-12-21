# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence


ROOT = Path(__file__).parent
MANIFESTS = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((ROOT / "manifests").glob("*.json"))]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}
assert len(CASES) == sum(len(manifest["testcases"]) for manifest in MANIFESTS)
FILES = [
    "model_index.json", "scheduler/scheduler_config.json", "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json", "tokenizer/chat_template.jinja", "text_encoder/config.json",
    "text_encoder/model.safetensors",
    "transformer/config.json", "transformer/diffusion_pytorch_model-*-of-*.safetensors",
    "transformer/diffusion_pytorch_model.safetensors.index.json", "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
]


def _select(config, manifest, case):
    def options(name):
        return {item.strip() for option in config.getoption(name, default=[]) or ()
                for item in option.split(",") if item.strip()}

    models = options("--e2e-model")
    cases = options("--e2e-testcase")
    if file := config.getoption("--e2e-models-file", default=None):
        models.update(line.strip() for line in Path(file).read_text(encoding="utf-8").splitlines()
                      if line.strip() and not line.lstrip().startswith("#"))
    if models and not models.intersection((manifest["family"], manifest["name"], manifest["hf_id"], case)):
        pytest.skip("Krea 2 is outside the requested model selection")
    if cases and case not in cases:
        pytest.skip("Krea 2 is outside the requested case selection")
    if not models and not cases and os.environ.get("TRTMC_E2E") != "1":
        pytest.skip("select Krea 2 explicitly")


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.e2e
@pytest.mark.parametrize("case_name", sorted(CASES))
def test_checkpoint_e2e(request, tmp_path, case_name):
    manifest, case = CASES[case_name]
    _select(request.config, manifest, case_name)
    from huggingface_hub import constants, snapshot_download

    path = Path(
        snapshot_download(
            manifest["hf_id"],
            revision=manifest["hf_revision"],
            allow_patterns=FILES,
            local_files_only=constants.HF_HUB_OFFLINE,
        )
    )
    assert path.name == manifest["hf_revision"]
    record_evidence("inputs", {"manifest": manifest, "case": case, "seed": case["seed"]})
    record_evidence("checkpoint", {"revision": path.name, "hf_id": manifest["hf_id"]})
    record_evidence("thresholds", {key: case[key] for key in ("minimum_psnr_db", "maximum_mean_absolute_error")})
    case_file = tmp_path / "case.json"
    case_file.write_text(json.dumps(case), encoding="utf-8")
    reference = [sys.executable, str(ROOT / "reference.py"), str(path), str(case_file), str(tmp_path)]
    with evidence_stage("reference"):
        subprocess.run(reference, check=True, timeout=1200)
    initial = tmp_path / "initial.f32"
    bundle = tmp_path / manifest["bundle"]
    record_evidence("reference", {"image": tmp_path / "reference.png", "initial_latents": initial})
    with evidence_stage("build"):
        build(BuildRequest(path, bundle, manifest["family"], manifest["task"], manifest["precision"],
                           tensor_parallel_size=manifest["tensor_parallel_size"],
                           max_sequence_length=manifest["max_sequence_length"],
                           quantization=manifest.get("quantization")))
    image = tmp_path / "native.png"
    native = [os.environ["TRTMC_BINARY"], "generate-image", str(bundle), "--runtime-root",
              os.environ["TRTMC_RUNTIME_ROOT"], "--prompt", case["prompt"],
              "--initial-latents-raw", str(initial), "--set", f"num_steps={case['num_steps']}",
              "--output", str(image)]
    record_evidence("commands", {"native": native, "reference": reference})
    with evidence_stage("native"):
        completed = subprocess.run(native, check=True, capture_output=True, text=True, timeout=1200)
    record_evidence("native", {"image": image, "stdout": completed.stdout, "stderr": completed.stderr})

    with Image.open(image) as handle:
        actual = np.asarray(handle.convert("RGB"), dtype=np.float32) / 255
    with Image.open(tmp_path / "reference.png") as handle:
        expected = np.asarray(handle.convert("RGB"), dtype=np.float32) / 255
    assert actual.shape == expected.shape == (case["height"], case["width"], 3)
    assert float(actual.std()) > 0.05 and float(expected.std()) > 0.05
    delta = actual - expected
    mse = float(np.mean(delta ** 2))
    psnr = 120.0 if mse == 0 else -10 * math.log10(mse)
    mae = float(np.mean(np.abs(delta)))
    record_evidence("comparison", {"psnr_db": psnr, "mean_absolute_error": mae})
    with evidence_stage("compare"):
        assert psnr >= case["minimum_psnr_db"]
        assert mae <= case["maximum_mean_absolute_error"]
