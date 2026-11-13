# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent full checkpoint-to-SDK document relevance comparison."""

import json
import os
from pathlib import Path
import subprocess
import numpy as np
import pytest
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "manifests/fastspeech2-conformer-fp32.json").read_text())


def selected(config, case):
    names = set()
    for option in ("--e2e-model", "--e2e-testcase"):
        for raw in config.getoption(option) or []:
            names.update(value.strip() for value in raw.split(",") if value.strip())
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        names.update(
            line.strip()
            for line in Path(models_file).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    return (not names and os.environ.get("TRTMC_E2E") == "1") or bool(
        names & {MANIFEST["family"], MANIFEST["name"], case["name"]}
    )


@pytest.fixture(scope="module")
def checkpoint():
    explicit = os.environ.get("TRTMC_FASTSPEECH2_CONFORMER_MODEL_DIR")
    if explicit:
        return Path(explicit)
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )


@pytest.fixture(scope="module")
def bundle(checkpoint, tmp_path_factory):
    target = tmp_path_factory.mktemp("fastspeech2_conformer") / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir=checkpoint,
                output_path=target,
                family=MANIFEST["family"],
                task=MANIFEST["task"],
                precision=MANIFEST["precision"],
            )
        )
    return target


@pytest.fixture(scope="module")
def reference(checkpoint):
    import torch
    from transformers import (
        FastSpeech2ConformerModel,
        FastSpeech2ConformerTokenizer,
        FastSpeech2ConformerHifiGan,
    )

    torch.set_float32_matmul_precision("highest")
    return (
        FastSpeech2ConformerTokenizer.from_pretrained(checkpoint, local_files_only=True),
        FastSpeech2ConformerModel.from_pretrained(checkpoint, local_files_only=True).eval(),
        FastSpeech2ConformerHifiGan.from_pretrained(
            checkpoint / "vocoder", local_files_only=True
        ).eval(),
    )


@pytest.mark.parametrize("case", MANIFEST["testcases"], ids=lambda case: case["name"])
def test_official_checkpoint_e2e(case, request, tmp_path):
    if not selected(request.config, case):
        pytest.skip("real E2E requires an explicit selection")
    checkpoint = request.getfixturevalue("checkpoint")
    target = request.getfixturevalue("bundle")
    tokenizer, model, vocoder = request.getfixturevalue("reference")
    source, destination = tmp_path / "input.json", tmp_path / "output.json"
    source.write_text(json.dumps({"text": case["text"]}))
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    record_evidence("inputs", {"manifest": MANIFEST, "case": case})
    record_evidence(
        "checkpoint",
        {
            "model_dir": str(checkpoint),
            "hf_id": MANIFEST["hf_id"],
            "hf_revision": MANIFEST["hf_revision"],
            "vocoder_hf_id": MANIFEST["vocoder_hf_id"],
            "vocoder_hf_revision": MANIFEST["vocoder_hf_revision"],
        },
    )
    with evidence_stage("native"):
        subprocess.run(
            [
                str(runtime / "test_fastspeech2_conformer_sdk_cpp"),
                str(target),
                str(runtime),
                str(source),
                str(destination),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=300,
        )
        actual = np.fromfile(str(destination) + ".f32", dtype=np.float32)
        metadata = json.loads(destination.read_text())
    import torch

    with evidence_stage("reference"), torch.inference_mode():
        ids = tokenizer(case["text"], return_tensors="pt").input_ids
        expected = vocoder(model(ids, return_dict=True).spectrogram).numpy().reshape(-1)
    record_evidence(
        "thresholds",
        {"absolute_sample_error": 0.001, "mean_absolute_error": 0.0001, "snr_db": 50.0},
    )
    with evidence_stage("compare"):
        assert metadata == {"sample_rate": 22050, "channels": 1, "frames": len(expected)}
        assert (
            actual.shape == expected.shape
            and np.isfinite(actual).all()
            and np.isfinite(expected).all()
        )
        np.testing.assert_allclose(actual, expected, atol=0.001, rtol=0)
        error = actual.astype(np.float64) - expected.astype(np.float64)
        assert np.abs(error).mean() <= 0.0001
        snr = 10 * np.log10(
            max(np.square(expected.astype(np.float64)).mean(), 1e-30)
            / max(np.square(error).mean(), 1e-30)
        )
        assert snr >= 50
    record_evidence("native", metadata)
    record_evidence(
        "reference", {"frames": len(expected), "input_ids": ids.tolist(), "snr_db": float(snr)}
    )
