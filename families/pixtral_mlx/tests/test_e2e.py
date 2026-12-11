# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Complete image-conditioned native generation against original MLX."""

import json
import os
from pathlib import Path
import subprocess
import sys
import pytest
from tensorrt_model_connect import BuildRequest, build
from tools.ci.environment import prepared_python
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
def reference_launch():
    interpreter = os.environ.get("TRTMC_PIXTRAL_MLX_REFERENCE_PYTHON")
    environment = dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    library_override = environment.get("TRTMC_PIXTRAL_MLX_REFERENCE_LIBRARY_PATH")
    if not interpreter:
        assert MANIFEST["reference_environment"] == "isolated"
        interpreter = prepared_python(ROOT.parents[2], MANIFEST["family"], environment)
        environment.pop("PYTHONPATH", None)
        environment.pop("PYTHONHOME", None)
        if sys.platform.startswith("linux") and not library_override:
            # MLX searches beside its own wheel. In CI, pip can satisfy its CUDA
            # dependencies from the base interpreter instead.
            python_paths = subprocess.check_output(
                [interpreter, "-I", "-c", "import json, sys; print(json.dumps(sys.path))"],
                text=True,
                env=environment,
                timeout=30,
            )
            paths = [
                str(directory)
                for site in map(Path, json.loads(python_paths))
                if site.is_absolute()
                for directory in sorted((site / "nvidia").glob("*/lib"))
                if directory.is_dir()
            ]
            if inherited := environment.get("LD_LIBRARY_PATH"):
                paths.append(inherited)
            if paths:
                environment["LD_LIBRARY_PATH"] = os.pathsep.join(dict.fromkeys(paths))
    if library_override:
        environment["LD_LIBRARY_PATH"] = library_override
    return interpreter, environment


@pytest.mark.parametrize("case_name", [case["name"] for case in MANIFEST["testcases"]])
def test_official_checkpoint_e2e(case_name, request, tmp_path):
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
    interpreter, environment = request.getfixturevalue("reference_launch")
    with evidence_stage("reference"):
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
    actual, expected = json.loads(destination.read_text()), json.loads(oracle_output.read_text())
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
    record_evidence("reference", {"output": str(oracle_output)})
