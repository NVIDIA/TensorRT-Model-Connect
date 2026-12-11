# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare native speech with the pinned acoustic model and vocoder."""

import json
import os
from pathlib import Path
from shutil import copyfile
import subprocess
from zipfile import ZipFile
import numpy as np
import pytest
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "manifests/fastspeech2-conformer-fp32.json").read_text())

CASES = {case["name"]: case for case in MANIFEST["testcases"]}

def selected(config, case_name):
    models = {
        name.strip()
        for raw in config.getoption("--e2e-model") or []
        for name in raw.split(",")
        if name.strip()
    }
    cases = {
        name.strip()
        for raw in config.getoption("--e2e-testcase") or []
        for name in raw.split(",")
        if name.strip()
    }
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        models.update(
            line.strip()
            for line in Path(models_file).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    if not models and not cases:
        return os.environ.get("TRTMC_E2E") == "1"
    return (not models or bool(models & {MANIFEST["family"], MANIFEST["name"]})) and (
        not cases or case_name in cases
    )


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    explicit = os.environ.get("TRTMC_FASTSPEECH2_CONFORMER_MODEL_DIR")
    provisioned = Path(explicit).resolve() if explicit else None
    if provisioned is not None and (provisioned / "config.json").is_file():
        yield provisioned
        return

    from huggingface_hub import snapshot_download

    acoustic = Path(snapshot_download(
        MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
    ))
    if provisioned is None:
        if (acoustic / "vocoder/config.json").is_file():
            yield acoustic
            return
        raise FileNotFoundError("FastSpeech2 E2E requires the staged companion vocoder and NLTK data")

    import nltk

    root = tmp_path_factory.mktemp("fastspeech2-checkpoint")
    for asset in acoustic.iterdir():
        if asset.is_file():
            (root / asset.name).symlink_to(asset)
    (root / "vocoder").symlink_to(provisioned / "vocoder", target_is_directory=True)

    nltk_root = root / "nltk_data"
    nltk_root.mkdir(mode=0o700)
    # Give NLTK files owned by the runner process even when the staged asset mount
    # belongs to the host runner account.
    for relative in ("corpora/cmudict.zip", "taggers/averaged_perceptron_tagger.zip"):
        target = nltk_root / relative
        target.parent.mkdir(exist_ok=True)
        copyfile(provisioned / "nltk_data" / relative, target)
    tagger = "averaged_perceptron_tagger_eng"
    unpacked = nltk_root / "taggers" / tagger
    unpacked.mkdir(parents=True)
    with ZipFile(provisioned / "nltk_data/taggers" / f"{tagger}.zip") as archive:
        for part in ("weights", "tagdict", "classes"):
            filename = f"{tagger}.{part}.json"
            (unpacked / filename).write_bytes(archive.read(f"{tagger}/{filename}"))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(nltk.data, "path", [str(nltk_root), *nltk.data.path])
        yield root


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
                tensor_parallel_size=MANIFEST["tensor_parallel_size"],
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


@pytest.mark.parametrize("case_name", CASES)
def test_official_checkpoint_e2e(case_name, request, tmp_path):
    if not selected(request.config, case_name):
        pytest.skip("real E2E requires an explicit selection")
    case = CASES[case_name]
    checkpoint = request.getfixturevalue("checkpoint")
    target = request.getfixturevalue("bundle")
    tokenizer, model, vocoder = request.getfixturevalue("reference")
    source, destination = tmp_path / "input.json", tmp_path / "output.json"
    source.write_text(json.dumps({"text": case["text"]}))
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    consumer = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"]) / "test_fastspeech2_conformer_sdk_cpp"
    record_evidence("inputs", {"manifest": MANIFEST, "case": case})
    record_evidence(
        "checkpoint",
        {
            "model_dir": str(checkpoint),
            "hf_id": MANIFEST["hf_id"],
            "hf_revision": MANIFEST["hf_revision"],
            "vocoder_hf_id": MANIFEST["vocoder_hf_id"],
            "vocoder_hf_revision": MANIFEST["vocoder_hf_revision"],
            "external_files": MANIFEST["external_files"],
        },
    )
    with evidence_stage("native"):
        subprocess.run(
            [
                str(consumer),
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
