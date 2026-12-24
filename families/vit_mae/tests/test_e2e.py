# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned ViT-MAE checkpoint -> TensorRT bundle -> native Task -> masked image patch features."""

import json
import os
from pathlib import Path
import subprocess

import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_stage, record_evidence

ROOT = Path(__file__).parent
MANIFESTS = [json.loads(path.read_text()) for path in sorted((ROOT / "manifests").glob("*.json"))]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}
assert len(CASES) == sum(len(manifest["testcases"]) for manifest in MANIFESTS)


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
    for manifest, case in CASES.values():
        if model_filters and not model_filters.intersection({"vit_mae", manifest["name"], case["name"]}):
            continue
        if case_filters and case["name"] not in case_filters:
            continue
        marks = [] if enabled else [pytest.mark.skip(reason="select ViT-MAE E2E explicitly")]
        parameters.append(pytest.param(case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def _checkpoint(manifest):
    path = os.environ.get("TRTMC_VIT_MAE_MODEL_DIR")
    if path:
        return Path(path)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=manifest["hf_id"], revision=manifest["hf_revision"],
                                  local_files_only=True))


def _reference(model_dir, inputs):
    import numpy as np
    import torch
    from transformers import AutoImageProcessor, ViTMAEModel

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    processor = AutoImageProcessor.from_pretrained(model_dir, use_fast=False, trust_remote_code=False)
    model = ViTMAEModel.from_pretrained(model_dir, dtype=torch.float32, trust_remote_code=False,
                                      attn_implementation="eager", use_kernels=False).cuda().eval()
    patches = (model.config.image_size // model.config.patch_size) ** 2
    grid = model.config.image_size // model.config.patch_size
    expected = []
    for image, seed in inputs:
        scores = np.random.RandomState(seed).randint(0, 2**32, size=patches, dtype=np.uint32)
        order = np.argsort(scores, kind="stable")
        ranks = np.argsort(order).astype(np.float32)
        pixels = processor(images=image, return_tensors="pt").pixel_values.cuda()
        with torch.inference_mode():
            output = model(pixels, noise=torch.from_numpy(ranks[None]).cuda())
        features = output.last_hidden_state[0].cpu().numpy()
        visible = output.ids_restore[0].argsort()[:features.shape[0] - 1].tolist()
        assert visible == order[:features.shape[0] - 1].tolist()
        tokens = [{"role": "class", "grid_row": 0, "grid_column": 0, "box": [0, 0, 0, 0]}]
        for index in visible:
            row, column = divmod(index, grid)
            tokens.append({"role": "patch", "grid_row": row, "grid_column": column,
                           "box": [column / grid, row / grid, (column + 1) / grid, (row + 1) / grid]})
        expected.append({"features": features, "tokens": tokens, "grid": [grid, grid],
                         "pixel_values": pixels.cpu().numpy()})
    return expected


def test_official_checkpoint_e2e(case_name, tmp_path):
    manifest, case = CASES[case_name]
    import numpy as np
    from families.vit_mae.tests.encoder_check import check_encoder

    assert case["reference_precision"] == "fp32"
    check_encoder()
    model_dir = _checkpoint(manifest)
    assert resolve_family(load_model_metadata(model_dir))[0] == "vit_mae"
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime))
    command = ["cmake", "--build", str(native_build), "--target", "vit_mae_e2e"]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": command})
        subprocess.run(command, check=True, timeout=1800)
    consumer = native_build / "vit_mae_e2e"
    assert consumer.is_file()
    generator = np.random.default_rng(case["fixture_seed"])
    images = [generator.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
              for height, width in case["image_shapes"]]
    first_seed, second_seed = case["mask_seeds"]
    inputs = [(images[0], first_seed), (images[1], second_seed), (images[0], first_seed), (images[0], second_seed)]
    record_evidence("inputs", {"manifest": manifest, "case": case})
    record_evidence("checkpoint", {"model_dir": str(model_dir), "hf_id": manifest["hf_id"],
                                    "hf_revision": manifest["hf_revision"]})
    with evidence_stage("reference"):
        expected = _reference(model_dir, inputs)
    assert not np.array_equal(expected[0]["features"], expected[1]["features"])
    assert expected[0]["tokens"] != expected[3]["tokens"]
    record_evidence("reference", expected)
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(model_dir, bundle, manifest["family"], manifest["task"], manifest["precision"],
                           tensor_parallel_size=manifest["tensor_parallel_size"],
                           quantization=manifest.get("quantization")))
    requests = tmp_path / "requests.json"
    requests.write_text(json.dumps([{"height": image.shape[0], "width": image.shape[1], "mask_seed": seed,
        "pixels": (image.astype(np.float32) / 255).reshape(-1).tolist()} for image, seed in inputs]))
    with evidence_stage("native"):
        command = [str(consumer), str(bundle), str(runtime), str(requests), str(tmp_path)]
        result = subprocess.run(command, check=True, text=True, capture_output=True, timeout=600)
        record_evidence("commands", {"argv": command})
        actual = json.loads(result.stdout.strip().splitlines()[-1])
    record_evidence("native", actual)
    with evidence_stage("compare"):
        assert len(actual) == len(expected)
        for index, (native, reference) in enumerate(zip(actual, expected)):
            pixels = np.fromfile(tmp_path / f"pixels-{index}.f32", dtype=np.float32)
            np.testing.assert_allclose(pixels.reshape(reference["pixel_values"].shape),
                                       reference["pixel_values"], atol=2e-6, rtol=0)
            assert native["shape"] == list(reference["features"].shape)
            assert native["grid"] == reference["grid"]
            np.testing.assert_allclose(np.asarray(native["features"]).reshape(native["shape"]),
                                       reference["features"], atol=case["max_abs_error"], rtol=0)
            assert len(native["tokens"]) == len(reference["tokens"])
            for token, wanted in zip(native["tokens"], reference["tokens"]):
                for field in ("role", "grid_row", "grid_column"):
                    assert token[field] == wanted[field]
                np.testing.assert_allclose(token["box"], wanted["box"], atol=1e-7, rtol=0)
        assert actual[0] == actual[2]
