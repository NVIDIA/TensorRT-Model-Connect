# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Complete native image-conditioned generation against pinned MLX output."""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import pytest
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "manifests/pixtral-mlx-affine-fp16.json").read_text())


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
    explicit = os.environ.get("TRTMC_PIXTRAL_MLX_MODEL_DIR")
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
    target = tmp_path_factory.mktemp("pixtral_mlx") / MANIFEST["bundle"]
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
def recorded_reference():
    reference = json.loads((ROOT / "fixtures/reference.json").read_text(encoding="utf-8"))
    assert reference["hf_id"] == MANIFEST["hf_id"]
    assert reference["hf_revision"] == MANIFEST["hf_revision"]
    assert set(reference["cases"]) == {case["name"] for case in MANIFEST["testcases"]}
    for case in MANIFEST["testcases"]:
        row = reference["cases"][case["name"]]
        assert row["inputs"] == {
            key: case[key] for key in ("image", "prompt", "image_first", "max_new_tokens")
        }
        assert sha256((ROOT / case["image"]).read_bytes()).hexdigest() == row["image_sha256"]
        assert row["output"]["text"] == case["expected_text"]
        tokens = row["output"]["token_ids"]
        assert 0 < len(tokens) <= case["max_new_tokens"] and tokens[-1] == 2
    return reference


def test_recorded_reference_contract(recorded_reference):
    assert recorded_reference["engine"]["mlx"] == "0.32.4"
    assert recorded_reference["engine"]["mlx_vlm"] == "0.7.12"


@pytest.mark.parametrize("case_name", [case["name"] for case in MANIFEST["testcases"]])
def test_official_checkpoint_e2e(case_name, request, tmp_path, recorded_reference):
    case = next(case for case in MANIFEST["testcases"] if case["name"] == case_name)
    if not selected(request.config, case):
        pytest.skip("real E2E requires an explicit selection")
    directory, target = request.getfixturevalue("checkpoint"), request.getfixturevalue("bundle")
    from PIL import Image

    image = ROOT / case["image"]
    pixels = tmp_path / "image.rgb"
    pixels.write_bytes(Image.open(image).convert("RGB").tobytes())
    source, destination, oracle_output = (
        tmp_path / "input.json",
        tmp_path / "native.json",
        tmp_path / "reference.json",
    )
    data = {key: case[key] for key in ("prompt", "max_new_tokens", "image_first")}
    data["pixels"] = str(pixels)
    source.write_text(json.dumps(data))
    record_evidence("inputs", {"manifest": MANIFEST, "case": case})
    record_evidence(
        "checkpoint",
        {
            "model_dir": str(directory),
            "hf_id": MANIFEST["hf_id"],
            "hf_revision": MANIFEST["hf_revision"],
        },
    )
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"]).resolve()
    assert (runtime / "libtrtmc_c.so.1").is_file(), runtime
    loader_paths = [str(runtime)]
    if inherited := os.environ.get("LD_LIBRARY_PATH"):
        loader_paths.append(inherited)
    native_env = {**os.environ, "LD_LIBRARY_PATH": os.pathsep.join(loader_paths)}
    with evidence_stage("native"):
        subprocess.run(
            [
                str(Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR") or runtime) / "test_pixtral_mlx_sdk_cpp"),
                str(target),
                str(runtime),
                str(source),
                str(destination),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=300,
            env=native_env,
        )
    with evidence_stage("reference"):
        expected = recorded_reference["cases"][case_name]["output"]
        interpreter = os.environ.get("TRTMC_PIXTRAL_MLX_REFERENCE_PYTHON")
        if interpreter:
            environment = dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
            if library_path := environment.get("TRTMC_PIXTRAL_MLX_REFERENCE_LIBRARY_PATH"):
                environment["LD_LIBRARY_PATH"] = library_path
            subprocess.run(
                [
                    interpreter,
                    str(ROOT / "reference.py"),
                    str(directory),
                    str(image),
                    case["prompt"],
                    str(oracle_output),
                    str(case["max_new_tokens"]),
                    "1" if case["image_first"] else "0",
                ],
                check=True,
                env=environment,
                capture_output=True,
                text=True,
                timeout=300,
            )
            assert json.loads(oracle_output.read_text()) == expected
    actual = json.loads(destination.read_text())
    record_evidence(
        "thresholds",
        {
            "exact_generated_token_ids": True,
            "exact_text": True,
            "literal_document_answer": case["expected_text"],
        },
    )
    with evidence_stage("compare"):
        assert expected["text"] == case["expected_text"]
        assert actual == expected
        assert actual["token_ids"] and actual["token_ids"][-1] == 2
    record_evidence("native", {"output": str(destination)})
    record_evidence(
        "reference",
        {
            "engine": recorded_reference["engine"],
            "fixture": str(ROOT / "fixtures/reference.json"),
            "live_replay": bool(interpreter),
            "output": expected,
        },
    )
