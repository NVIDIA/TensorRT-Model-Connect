# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned checkpoint -> bundle -> native task -> independent CPU reference.

Every manifest in ``manifests/`` is one case. The fp32 case is the structural gate: each map
must match the reference within ``atol=0.001`` and ``rtol=0.0001``. A case that names
``max_relative_l2`` (the fp16 one) is gated by the largest absolute error, the relative L2 error
of each map and the smallest per-position cosine over the channels, because fp16 rounding
alone already moves single values far past the fp32 tolerance.
"""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence

FAMILY = "tipsv2_dpt"
TASKS = frozenset({"image_to_spatial_features"})
MANIFESTS = [
    json.loads(path.read_text())
    for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}


@pytest.mark.parametrize("case_name", sorted(CASES))
def test_official_checkpoint_e2e(pytestconfig, tmp_path, case_name):
    manifest, case = CASES[case_name]
    if not _selected(pytestconfig, manifest, case_name):
        pytest.skip("select tipsv2_dpt with an explicit E2E selector")
    import torch
    from PIL import Image
    import importlib.util
    from safetensors.torch import load_file
    from torchvision import transforms

    record_evidence("inputs", {"manifest": manifest, "case_name": case_name})
    model_dir = os.environ.get("TRTMC_TIPSV2_DPT_MODEL_DIR")
    staged_reference = None
    if model_dir:
        reference_file = Path(model_dir) / manifest["external_files"][0]["path"]
        if reference_file.is_file():
            staged_reference = reference_file
            if not (Path(model_dir) / "config.json").is_file():
                model_dir = None
    if not model_dir:
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(
            manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
        )
    binary, runtime = Path(os.environ["TRTMC_BINARY"]), Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert (runtime / "libtrtmc_model_tipsv2_dpt.so").is_file()
    bundle = tmp_path / manifest["bundle"]
    build(
        BuildRequest(
            model_dir=Path(model_dir),
            output_path=bundle,
            family=FAMILY,
            task=manifest["task"],
            precision=manifest["precision"],
            tensor_parallel_size=manifest["tensor_parallel_size"],
        )
    )
    torch.set_num_threads(4)
    code = manifest["reference_code"]
    explicit = os.environ.get("TRTMC_TIPSV2_DPT_REFERENCE_ROOT")
    if explicit:
        reference_path = Path(explicit) / code["filename"]
    elif staged_reference is not None:
        reference_path = staged_reference
    else:
        from huggingface_hub import hf_hub_download

        reference_path = Path(
            hf_hub_download(
                code["hf_id"], code["filename"], revision=code["hf_revision"], local_files_only=True
            )
        )
    spec = importlib.util.spec_from_file_location("tipsv2_pinned_reference", reference_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    reference = module.vit_base(
        img_size=448,
        patch_size=14,
        ffn_layer="mlp",
        block_chunks=0,
        init_values=1.0,
        interpolate_antialias=True,
        interpolate_offset=0.0,
    ).eval()
    tensors = load_file(str(Path(model_dir) / "model.safetensors"))
    reference.load_state_dict(
        {
            k.removeprefix("vision_encoder."): v
            for k, v in tensors.items()
            if k.startswith("vision_encoder.")
        },
        strict=True,
    )
    stages = json.loads((Path(model_dir) / "config.json").read_text())["backbone_config"][
        "out_indices"
    ]
    processor = transforms.Compose([transforms.Resize((448, 448)), transforms.ToTensor()])
    pixels = np.random.default_rng(503).integers(0, 256, (448, 448, 3), dtype=np.uint8)
    # Native-resolution single-canvas inputs preserve the published processor defaults.
    for index, source in enumerate((pixels, pixels[::-1].copy())):
        image = Image.fromarray(source)
        path = tmp_path / f"input-{index}.png"
        image.save(path)
        record_evidence("inputs", {"image": path})
        result = subprocess.run(
            [
                str(binary),
                "extract-features",
                str(bundle),
                "--runtime-root",
                str(runtime),
                "--task",
                manifest["task"],
                "--image",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=180,
        )
        actual = json.loads(result.stdout)
        pixels_chw = processor(image)[None]
        assert tuple(pixels_chw.shape) == (1, 3, 448, 448)
        with torch.inference_mode():
            expected = reference.get_intermediate_layers(
                pixels_chw, n=[s - 1 for s in stages], reshape=True, norm=True
            )
        height = width = 448
        assert actual["processed_image_height"] == height
        assert actual["processed_image_width"] == width
        assert len(actual["maps"]) == len(expected) == 4
        for stage, native, features in zip(stages, actual["maps"], expected):
            features = features.numpy()[0]
            assert native["shape"] == list(features.shape)
            assert native["name"] == f"stage{stage}"
            assert native["axes"] == ["channel", "y", "x"]
            assert native["stride_y"] == native["stride_x"] == 14
            values = np.asarray(native["values"], dtype=np.float32).reshape(features.shape)
            assert np.isfinite(values).all()
            record_evidence("native", values)
            record_evidence("reference", features)
            _check_map(native["name"], values, features, case)
        transform = actual["source_to_processed"]
        assert transform["scale_y"] == transform["scale_x"] == 1.0
        assert transform["offset_y"] == transform["offset_x"] == 0.0
        assert transform["coordinates"] == "image_edges"


def _check_map(name, values, features, case):
    if "max_relative_l2" not in case:
        np.testing.assert_allclose(values, features, atol=0.001, rtol=0.0001)
        return
    error = values.astype(np.float64) - features
    largest = float(np.abs(error).max())
    relative = float(np.linalg.norm(error) / np.linalg.norm(features))
    columns = values.reshape(len(values), -1).astype(np.float64)
    expected = features.reshape(len(features), -1).astype(np.float64)
    cosine = float(
        (
            (columns * expected).sum(0)
            / (np.linalg.norm(columns, axis=0) * np.linalg.norm(expected, axis=0))
        ).min()
    )
    print(f"{name}: max abs {largest:.3e} relative L2 {relative:.3e} min cosine {cosine:.6f}")
    record_evidence("metrics", {"map": name, "max_abs": largest, "relative_l2": relative})
    assert largest <= case["max_abs_error"], (name, largest)
    assert relative <= case["max_relative_l2"], (name, relative)
    assert cosine >= case["min_token_cosine"], (name, cosine)


def _selected(config, manifest, case_name):
    models = set()
    for value in config.getoption("--e2e-model") or []:
        models.update(value.split(","))
    selected_file = config.getoption("--e2e-models-file")
    if selected_file:
        models.update(
            line.strip()
            for line in Path(selected_file).read_text().splitlines()
            if not line.lstrip().startswith("#")
        )
    cases = set()
    for value in config.getoption("--e2e-testcase") or []:
        cases.update(value.split(","))
    return (
        bool(models or cases)
        and (not models or bool(models & {FAMILY, manifest["name"], case_name}))
        and (not cases or case_name in cases)
    )
