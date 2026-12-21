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

FAMILY = "vipllava"
TASKS = frozenset({"image_to_spatial_features"})
MANIFEST = json.loads((Path(__file__).parent / "manifests/vip-llava-7b.json").read_text())


@pytest.mark.parametrize("case_name", [case["name"] for case in MANIFEST["testcases"]])
def test_official_checkpoint_e2e(pytestconfig, tmp_path, case_name):
    if not _selected(pytestconfig, case_name):
        pytest.skip("select vipllava with an explicit E2E selector")
    import torch
    from PIL import Image, ImageOps
    from transformers import VipLlavaModel, CLIPImageProcessor

    model_dir = os.environ.get("TRTMC_VIPLLAVA_MODEL_DIR")
    if not model_dir:
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(
            MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    binary, runtime = Path(os.environ["TRTMC_BINARY"]), Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert (runtime / "libtrtmc_model_vipllava.so").is_file()
    bundle = tmp_path / MANIFEST["bundle"]
    build(
        BuildRequest(
            model_dir=Path(model_dir),
            output_path=bundle,
            family=FAMILY,
            task=MANIFEST["task"],
            precision=MANIFEST["precision"],
            tensor_parallel_size=MANIFEST["tensor_parallel_size"],
        )
    )
    torch.set_num_threads(4)
    processor = CLIPImageProcessor.from_pretrained(model_dir)
    reference, loading = VipLlavaModel.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="eager", output_loading_info=True
    )
    assert not loading["missing_keys"]
    assert not loading["mismatched_keys"]
    reference = reference.eval()
    # Small CPU rounding differences can amplify through the tapped encoder blocks.
    reference.vision_tower.double()
    reference.multi_modal_projector.double()
    pixels = np.random.default_rng(497).integers(0, 256, (336, 336, 3), dtype=np.uint8)
    # Prepare all fixtures on the supported single-image canvas.
    with Image.open(Path(__file__).parent / "data/vehicle.jpeg") as photograph:
        vehicle = ImageOps.fit(photograph.convert("RGB"), (336, 336), Image.Resampling.BICUBIC)
    fixtures = (
        ("seeded-noise", Image.fromarray(pixels)),
        ("flipped-noise", Image.fromarray(pixels[::-1].copy())),
        ("vehicle-photo", vehicle),
    )
    image_paths = {name: tmp_path / f"{name}.png" for name, _ in fixtures}
    for name, image in fixtures:
        image.save(image_paths[name])
    record_evidence(
        "inputs", {"images": list(image_paths.values()), "fixture_names": list(image_paths)}
    )
    atol, rtol = 0.001, 0.0001
    record_evidence("thresholds", {"atol": atol, "rtol": rtol})
    for name, image in fixtures:
        result = subprocess.run(
            [
                str(binary),
                "extract-features",
                str(bundle),
                "--runtime-root",
                str(runtime),
                "--task",
                MANIFEST["task"],
                "--image",
                str(image_paths[name]),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=180,
        )
        actual = json.loads(result.stdout)
        pixel_values = processor(images=image, return_tensors="pt")["pixel_values"]
        assert tuple(pixel_values.shape) == (1, 3, 336, 336)
        with torch.inference_mode():
            expected = (
                reference.get_image_features(pixel_values=pixel_values.double())
                .pooler_output.reshape(1, 24, 24, 4096)
                .permute(0, 3, 1, 2)
            )
            expected = [expected]
        height, width = pixel_values.shape[-2:]
        assert actual["processed_image_height"] == height
        assert actual["processed_image_width"] == width
        assert len(actual["maps"]) == len(expected) == 1
        for native, features in zip(actual["maps"], expected):
            features = features.numpy()[0]
            assert native["shape"] == list(features.shape)
            assert native["name"] == "image_features"
            assert native["axes"] == ["channel", "y", "x"]
            assert native["stride_y"] == native["stride_x"] == 14
            values = np.asarray(native["values"], dtype=np.float32).reshape(features.shape)
            record_evidence("native", {"fixture": name, "values": values})
            record_evidence("reference", {"fixture": name, "values": features})
            assert np.isfinite(values).all()
            np.testing.assert_allclose(
                values, features, atol=atol, rtol=rtol, err_msg=f"fixture: {name}"
            )
        transform = actual["source_to_processed"]
        assert transform["scale_y"] == transform["scale_x"] == 1.0
        assert transform["offset_y"] == transform["offset_x"] == 0.0
        assert transform["coordinates"] == "image_edges"


def _selected(config, case_name):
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
        and (not models or bool(models & {FAMILY, case_name}))
        and (not cases or case_name in cases)
    )
