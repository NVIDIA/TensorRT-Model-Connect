# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned checkpoint -> bundle -> native task -> independent CPU reference."""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence
from tools.variant_coverage import covers_variant

FAMILY = "hyperclovax_vision"
TASKS = frozenset({"image_to_spatial_features"})
MANIFESTS = [
    json.loads(path.read_text())
    for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
]


def _cases(precision, quantization=None):
    """Testcase names of every manifest built at this precision and quantization."""
    return [
        case["name"]
        for manifest in MANIFESTS
        if manifest["precision"] == precision and manifest.get("quantization") == quantization
        for case in manifest["testcases"]
    ]


def _find_case(case_name):
    """``(manifest, testcase)`` that declares this testcase name."""
    return next(
        (manifest, case)
        for manifest in MANIFESTS
        for case in manifest["testcases"]
        if case["name"] == case_name
    )


@covers_variant(precision="fp32")
@pytest.mark.parametrize("case_name", _cases("fp32"))
def test_official_checkpoint_e2e(pytestconfig, tmp_path, case_name):
    _check_case(pytestconfig, tmp_path, case_name)


@covers_variant(precision="fp16")
@pytest.mark.parametrize("case_name", _cases("fp16"))
def test_official_checkpoint_fp16_e2e(pytestconfig, tmp_path, case_name):
    _check_case(pytestconfig, tmp_path, case_name)


def _check_case(pytestconfig, tmp_path, case_name):
    manifest, case = _find_case(case_name)
    if not _selected(pytestconfig, manifest, case_name):
        pytest.skip("select hyperclovax_vision with an explicit E2E selector")
    import torch
    from PIL import Image, ImageOps
    from transformers import Qwen2VLImageProcessor
    from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLVisionConfig
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
        Qwen2_5_VisionTransformerPretrainedModel,
    )
    from safetensors import safe_open

    record_evidence("inputs", {"manifest": manifest, "case_name": case_name})
    model_dir = os.environ.get("TRTMC_HYPERCLOVAX_VISION_MODEL_DIR")
    if not model_dir:
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(
            manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
        )
    binary, runtime = Path(os.environ["TRTMC_BINARY"]), Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert (runtime / "libtrtmc_model_hyperclovax_vision.so").is_file()
    bundle = tmp_path / manifest["bundle"]
    build(
        BuildRequest(
            model_dir=Path(model_dir),
            output_path=bundle,
            family=FAMILY,
            task=manifest["task"],
            precision=manifest["precision"],
            quantization=manifest.get("quantization"),
            tensor_parallel_size=manifest["tensor_parallel_size"],
        )
    )
    torch.set_num_threads(4)
    config = json.loads((Path(model_dir) / "config.json").read_text())
    processor_config = json.loads((Path(model_dir) / "processor_config.json").read_text())[
        "image_processor"
    ]
    processor = Qwen2VLImageProcessor(**processor_config)
    vision_config = Qwen2_5_VLVisionConfig(**config["vision_config"])
    vision_config._attn_implementation = "eager"
    reference = Qwen2_5_VisionTransformerPretrainedModel(vision_config).eval()
    projector = torch.nn.Linear(vision_config.out_hidden_size, config["hidden_size"]).eval()
    index = json.loads((Path(model_dir) / "model.safetensors.index.json").read_text())["weight_map"]
    selected = {
        k: v
        for k, v in index.items()
        if k.startswith(("model.vision_model.", "model.vision_projector."))
    }
    vision, projection = {}, {}
    for shard in sorted(set(selected.values())):
        with safe_open(str(Path(model_dir) / shard), framework="pt", device="cpu") as stream:
            for name, owner in selected.items():
                if owner == shard:
                    if name.startswith("model.vision_model."):
                        vision[name.removeprefix("model.vision_model.")] = stream.get_tensor(name)
                    else:
                        projection[name.removeprefix("model.vision_projector.")] = (
                            stream.get_tensor(name)
                        )
    reference.load_state_dict(vision, strict=True)
    projector.load_state_dict(projection, strict=True)
    del vision, projection
    pixels = np.random.default_rng(445).integers(0, 256, (224, 224, 3), dtype=np.uint8)
    # Prepare all fixtures at the supported native resolution.
    with Image.open(Path(__file__).parent / "data/vehicle.jpeg") as photograph:
        vehicle = ImageOps.fit(photograph.convert("RGB"), (224, 224), Image.Resampling.BICUBIC)
    fixtures = (
        ("seeded-noise", Image.fromarray(pixels)),
        ("flipped-noise", Image.fromarray(pixels[::-1].copy())),
        ("vehicle-photo", vehicle),
    )
    for name, image in fixtures:
        path = tmp_path / f"{name}.png"
        image.save(path)
        record_evidence("inputs", {"fixture": name, "image": path})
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
        inputs = processor(images=image, return_tensors="pt")
        assert inputs["image_grid_thw"].tolist() == [[1, 16, 16]]
        assert tuple(inputs["pixel_values"].shape) == (256, 1176)
        with torch.inference_mode():
            vision = reference(inputs["pixel_values"], grid_thw=inputs["image_grid_thw"])
            expected = [projector(vision.pooler_output).reshape(1, 8, 8, 5120).permute(0, 3, 1, 2)]
        height = width = 224
        assert actual["processed_image_height"] == height
        assert actual["processed_image_width"] == width
        assert len(actual["maps"]) == len(expected) == 1
        for native, features in zip(actual["maps"], expected):
            features = features.numpy()[0]
            record_evidence("reference", features)
            assert native["shape"] == list(features.shape)
            assert native["name"] == "image_features"
            assert native["axes"] == ["channel", "y", "x"]
            assert native["stride_y"] == native["stride_x"] == 28
            values = np.asarray(native["values"], dtype=np.float32).reshape(features.shape)
            record_evidence("native", values)
            assert np.isfinite(values).all()
            if "min_cosine" in case:
                # A 16-bit or quantized engine is gated by direction and size of its error.
                n, r = values.astype(np.float64).ravel(), features.astype(np.float64).ravel()
                cosine = float(n @ r / (np.linalg.norm(n) * np.linalg.norm(r)))
                relative_l2 = float(np.linalg.norm(n - r) / np.linalg.norm(r))
                record_evidence("metrics", {"cosine": cosine, "relative_l2": relative_l2})
                assert cosine >= case["min_cosine"], f"{case_name} {name}: cosine {cosine}"
                assert relative_l2 <= case["max_relative_l2"], (
                    f"{case_name} {name}: relative L2 {relative_l2}"
                )
            else:
                np.testing.assert_allclose(
                    values, features, atol=0.001, rtol=0.0001, err_msg=f"fixture: {name}"
                )
        transform = actual["source_to_processed"]
        assert transform["scale_y"] == transform["scale_x"] == 1.0
        assert transform["offset_y"] == transform["offset_x"] == 0.0
        assert transform["coordinates"] == "image_edges"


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
